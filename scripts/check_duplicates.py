"""Duplicate and near-duplicate check, inside and across datasets, before any split is trusted.

1. Exact copies: MD5 of every raw image file (SODA and Ajwa-or-Medjool), when data/raw/ is present.
2. Near copies of the used photos, on the cropped fruit (the full frame is mostly plain background,
   so a hash of the full frame calls almost everything "similar"):
   - perceptual hash (pHash, 64 bit) with Hamming distance <= 6
   - DINOv2 cosine similarity >= 0.95 (needs data/features/fruit.npz)
   A near pair inside one date group is expected (same date, burst of photos). A near pair across
   date groups or varieties would be a leak or a labelling error, and is listed for a look by eye.
Output: results/duplicates.csv and a printed summary.
"""
import hashlib
import sys
from itertools import combinations
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import BACKGROUND_GREY, FEATURES, META, PROCESSED, RAW, RESULTS  # noqa: E402


def exact_copies():
    files = [p for p in RAW.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and ".cache" not in p.parts]
    if not files:
        return None
    md5 = pd.DataFrame({"file": [str(p.relative_to(RAW)) for p in files],
                        "md5": [hashlib.md5(p.read_bytes()).hexdigest() for p in files]})
    md5["dataset"] = md5["file"].str.split("/").str[0]
    dup = md5[md5.duplicated("md5", keep=False)].sort_values("md5")
    within = dup.groupby("md5")["dataset"].nunique().eq(1).sum()
    across = dup.groupby("md5")["dataset"].nunique().gt(1).sum()
    return len(files), within, across


def main():
    rows = []
    ex = exact_copies()
    if ex:
        print(f"raw files: {ex[0]}; byte-identical sets inside one dataset: {ex[1]}; across datasets: {ex[2]}")

    p = pd.read_csv(META / "photos.csv", dtype={"stem": str})
    used = p[p["use"].isin(["main", "other_setup"])].reset_index(drop=True)
    hashes = []
    for v, s in zip(used["variety"], used["stem"]):
        im = Image.open(PROCESSED / "fruit" / v / f"{s}.webp").convert("RGBA")
        flat = Image.new("RGB", im.size, BACKGROUND_GREY)
        flat.paste(im, mask=im.split()[-1])
        hashes.append(imagehash.phash(flat))
    H = np.array([h.hash.flatten() for h in hashes])
    D = (H[:, None, :] != H[None, :, :]).sum(-1)

    cos = None
    if (FEATURES / "fruit.npz").exists():
        C = np.load(FEATURES / "fruit.npz")["C"][:, 0]
        C = C / np.linalg.norm(C, axis=1, keepdims=True)
        cos = C @ C.T

    for i, j in combinations(range(len(used)), 2):
        near_hash = D[i, j] <= 6
        near_dino = cos is not None and cos[i, j] >= 0.95
        if near_hash or near_dino:
            same_group = used.at[i, "date_group"] == used.at[j, "date_group"]
            rows.append({"a": f"{used.at[i, 'variety']}/{used.at[i, 'stem']}", "b": f"{used.at[j, 'variety']}/{used.at[j, 'stem']}",
                         "phash_distance": int(D[i, j]), "dino_cosine": None if cos is None else round(float(cos[i, j]), 3),
                         "same_date_group": same_group,
                         "same_variety": used.at[i, "variety"] == used.at[j, "variety"]})
    out = pd.DataFrame(rows, columns=["a", "b", "phash_distance", "dino_cosine", "same_date_group", "same_variety"])
    out.to_csv(RESULTS / "duplicates.csv", index=False)
    across = out[~out["same_date_group"]]
    inside = out[out["same_date_group"]]
    print(f"used photos: {len(used)}; screened pairs (pHash <= 6 or DINOv2 >= 0.95): {len(out)}")
    print(f"  inside one date group: {len(inside)} (expected: same date, burst of photos)")
    print(f"  across date groups: {len(across)}; of these with DINOv2 cosine >= 0.95: {(across['dino_cosine'] >= 0.95).sum()}; "
          f"highest DINOv2 cosine across groups: {across['dino_cosine'].max()}")
    if len(across):
        print("  most similar pairs across date groups (look at them by eye):")
        print(across.sort_values("dino_cosine", ascending=False).head(5).to_string(index=False))


if __name__ == "__main__":
    main()
