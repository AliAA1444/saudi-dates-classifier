"""Phase 1 audit, step 1: list every photo, read EXIF, hash it, and draw thumbnail sheets.

Output:
  data/metadata/photos_raw.csv   one row per photo (SODA and Ajwa-or-Medjool)
  work/sheets/*.jpg              thumbnail sheets, sorted by capture time (checked by eye)

The by-eye labels (fruit / pit / pile / held in a hand, and the session of photos without EXIF)
are written by hand in data/metadata/manual_labels.csv. scripts/build_metadata.py combines both.
Run from the repository root:  python scripts/audit_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.audit import aom_table, contact_sheet, soda_table  # noqa: E402
from src.config import AOM_DIR, META, ROOT, SODA_DIR  # noqa: E402

SHEETS = ROOT / "work" / "sheets"


def png_mask_fraction(png_rel):
    """Share of the original frame covered by the fruit mask (pits are much smaller than fruits)."""
    if not isinstance(png_rel, str):
        return np.nan
    with Image.open(SODA_DIR / png_rel) as im:
        a = np.asarray(im.convert("RGBA"))[..., 3] > 127
    return float(a.mean())


def main():
    soda = soda_table()
    soda["mask_fraction"] = [png_mask_fraction(p) for p in soda["png"]]
    aom = aom_table() if AOM_DIR.exists() else soda.iloc[:0].copy()
    aom["mask_fraction"] = np.nan
    table = pd.concat([soda, aom], ignore_index=True)
    META.mkdir(parents=True, exist_ok=True)
    table.to_csv(META / "photos_raw.csv", index=False)
    print(f"{len(table)} photos -> {META / 'photos_raw.csv'}")

    for variety, df in soda.groupby("variety"):
        paths, labels = [], []
        for _, r in df.iterrows():
            paths.append(SODA_DIR / (r["png"] if isinstance(r["png"], str) else r["jpg"]))
            t = r["capture_time"].strftime("%m-%d %H:%M:%S") if pd.notna(r["capture_time"]) else "no exif"
            area = f" a={r['mask_fraction']:.3f}" if pd.notna(r["mask_fraction"]) else " JPG only"
            labels.append(f"{r['stem'][-10:]}\n{t}{area}")
        tag = variety.replace(" ", "_")
        contact_sheet(paths, labels, SHEETS / f"soda_{tag}.jpg", thumb=160, columns=10,
                      title=f"SODA {variety}: {len(df)} photos, sorted by capture time")
    for variety, df in aom.groupby("variety"):
        paths = [AOM_DIR / p for p in df["jpg"]]
        labels = [f"{s[-12:]}\n{t.strftime('%m-%d %H:%M') if pd.notna(t) else 'no exif'}"
                  for s, t in zip(df["stem"], df["capture_time"])]
        contact_sheet(paths, labels, SHEETS / f"aom_{variety}.jpg", thumb=130, columns=12,
                      title=f"Ajwa-or-Medjool {variety}: {len(df)} photos")
    print(f"sheets -> {SHEETS}")


if __name__ == "__main__":
    main()
