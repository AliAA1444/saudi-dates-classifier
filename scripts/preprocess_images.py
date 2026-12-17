"""Phase 2, step 1: background removal and cropping for every photo that is used.

For each photo with use = main or other_setup in data/metadata/photos.csv:
  data/processed/fruit/<variety>/<stem>.webp       fruit only (transparent background), cropped,
                                                   longest side 256 px, lossless
  data/processed/background/<variety>/<stem>.webp  the whole photo with the fruit cut out (transparent),
                                                   longest side 256 px, used only for the session test
  data/metadata/preprocess_log.csv                 mask size and overlap with SODA's own PNG mask

These processed images are small and in the repository, so every table can be rebuilt from them
without downloading the raw data. Run from the repository root:  python scripts/preprocess_images.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.audit import open_upright  # noqa: E402
from src.config import META, PROCESSED, SODA_DIR  # noqa: E402
from src.preprocess import crop_to_fruit, fruit_rgba, mask_iou  # noqa: E402

FRUIT_SIZE = 256
BACKGROUND_SIZE = 256


def background_only(photo: Image.Image, fruit: Image.Image) -> Image.Image:
    """The photo with the fruit (and a small band around it) made transparent."""
    fruit_mask = np.asarray(fruit)[..., 3] > 127
    grow = max(3, int(0.01 * max(photo.size)))
    fruit_mask = ndimage.binary_dilation(fruit_mask, iterations=grow)
    rgba = np.dstack([np.asarray(photo.convert("RGB")), np.where(fruit_mask, 0, 255).astype(np.uint8)])
    out = Image.fromarray(rgba, "RGBA")
    out.thumbnail((BACKGROUND_SIZE, BACKGROUND_SIZE), Image.LANCZOS)
    return out


def main():
    photos = pd.read_csv(META / "photos.csv", dtype={"stem": str})
    todo = photos[photos["use"].isin(["main", "other_setup"])]
    log = []
    for n, (_, r) in enumerate(todo.iterrows(), 1):
        out_fruit = PROCESSED / "fruit" / r["variety"] / f"{r['stem']}.webp"
        out_bg = PROCESSED / "background" / r["variety"] / f"{r['stem']}.webp"
        photo = open_upright(SODA_DIR / r["jpg"]).convert("RGB")
        fruit = fruit_rgba(photo)
        iou = np.nan
        if isinstance(r["png"], str):
            iou = mask_iou(fruit, open_upright(SODA_DIR / r["png"]))
        crop = crop_to_fruit(fruit, size=FRUIT_SIZE)
        out_fruit.parent.mkdir(parents=True, exist_ok=True)
        out_bg.parent.mkdir(parents=True, exist_ok=True)
        crop.save(out_fruit, "WEBP", lossless=True, quality=100, method=6)
        background_only(photo, fruit).save(out_bg, "WEBP", quality=80, method=6)
        log.append({"variety": r["variety"], "stem": r["stem"], "use": r["use"],
                    "fruit_fraction": round(float((np.asarray(fruit)[..., 3] > 127).mean()), 5),
                    "iou_with_soda_png": round(float(iou), 5)})
        if n % 25 == 0:
            print(f"{n}/{len(todo)}", flush=True)
    log = pd.DataFrame(log)
    log.to_csv(META / "preprocess_log.csv", index=False)
    print(log.groupby("use")["iou_with_soda_png"].describe())


if __name__ == "__main__":
    main()
