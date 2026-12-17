"""Phase 2, step 2: compute feature sets A, B, C for every processed fruit image (8 rotations/flips each),
and two background-only feature sets for the session test.

Output (not in git, rebuilt in a few minutes from data/processed/):
  data/features/fruit.npz       A [n, 8, 18], B [n, 8, 50], C [n, 8, 768] + photo index
  data/features/background.npz  BG_HSV [n, 32], BG_DINO [n, 768]
Run from the repository root:  python scripts/extract_features.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import BACKGROUND_GREY, FEATURES, META, PROCESSED  # noqa: E402
from src.features import TRANSFORMS, DinoEmbedder, hsv_histogram, lbp_histogram, lbp_hsv, variant  # noqa: E402


def photo_index() -> pd.DataFrame:
    p = pd.read_csv(META / "photos.csv", dtype={"stem": str})
    return p[p["use"].isin(["main", "other_setup"])].reset_index(drop=True)[
        ["variety", "stem", "use", "setup", "date_group"]]


def background_hsv(rgba: Image.Image) -> np.ndarray:
    """HSV histogram of the background pixels only (colour and light of the scene, no fruit)."""
    arr = np.asarray(rgba)
    keep = arr[..., 3] > 127
    hsv = np.asarray(Image.fromarray(arr[..., :3]).convert("HSV"))
    parts = []
    for c, bins in zip(range(3), (16, 8, 8)):
        h, _ = np.histogram(hsv[..., c][keep], bins=bins, range=(0, 256))
        parts.append(h / max(h.sum(), 1))
    return np.concatenate(parts)


def grey_fill(rgba: Image.Image) -> Image.Image:
    """Background-only photo with the cut-out fruit area painted grey, as an RGBA image fully opaque."""
    base = Image.new("RGBA", rgba.size, BACKGROUND_GREY + (255,))
    base.alpha_composite(rgba)
    return base


def main():
    idx = photo_index()
    FEATURES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fruits = [Image.open(PROCESSED / "fruit" / v / f"{s}.webp").convert("RGBA") for v, s in zip(idx.variety, idx.stem)]
    k = len(TRANSFORMS)
    A = np.stack([[lbp_histogram(variant(im, j)) for j in range(k)] for im in fruits]).astype(np.float32)
    B = np.stack([[lbp_hsv(variant(im, j)) for j in range(k)] for im in fruits]).astype(np.float32)
    print(f"A {A.shape}, B {B.shape} in {time.time() - t0:.0f}s", flush=True)

    dino = DinoEmbedder(device="cpu")  # CPU: same numbers on every machine (and on Colab)
    flat = [variant(im, j) for im in fruits for j in range(k)]
    C = dino(flat).reshape(len(fruits), k, -1).astype(np.float32)
    print(f"C {C.shape} in {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(FEATURES / "fruit.npz", A=A, B=B, C=C, **{f"idx_{c}": idx[c].to_numpy(dtype=str) for c in idx})

    backs = [Image.open(PROCESSED / "background" / v / f"{s}.webp").convert("RGBA") for v, s in zip(idx.variety, idx.stem)]
    BG_HSV = np.stack([background_hsv(im) for im in backs]).astype(np.float32)
    BG_DINO = dino([grey_fill(im) for im in backs]).astype(np.float32)
    np.savez_compressed(FEATURES / "background.npz", BG_HSV=BG_HSV, BG_DINO=BG_DINO)
    print(f"background features in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
