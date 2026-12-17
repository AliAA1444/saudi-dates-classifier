"""Data audit: one row per photo with its files, EXIF time, camera and perceptual hash.

Also draws thumbnail sheets (photos sorted by capture time) that we check by eye
to find date pits and to confirm the date groups.
"""
from datetime import datetime
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .config import AOM_DIR, SODA_DIR, english_name

IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def read_exif(path: Path) -> dict:
    """Capture time, camera and size from the JPG EXIF (empty values if missing)."""
    with Image.open(path) as im:
        exif = im.getexif()
        sub = exif.get_ifd(0x8769)  # Exif sub-IFD
        raw_time = sub.get(36867) or sub.get(36868) or exif.get(306)  # DateTimeOriginal / Digitized / DateTime
        subsec = sub.get(37521) or ""
        time = None
        if raw_time:
            try:
                time = datetime.strptime(str(raw_time).strip(), "%Y:%m:%d %H:%M:%S")
                if str(subsec).strip().isdigit():
                    time = time.replace(microsecond=int(str(subsec).strip()[:6].ljust(6, "0")))
            except ValueError:
                time = None
        return {
            "capture_time": time,
            "camera": " ".join(str(x).strip() for x in (exif.get(271), exif.get(272)) if x) or None,
            "orientation": exif.get(274),
            "width": im.width,
            "height": im.height,
        }


def open_upright(path: Path) -> Image.Image:
    """Open an image and apply its EXIF rotation, so it is shown the right way up."""
    im = Image.open(path)
    return ImageOps.exif_transpose(im)


def photo_hash(path: Path) -> str:
    """Perceptual hash (64 bit) of the photo, used to find duplicates and near-duplicates."""
    im = open_upright(path)
    if im.mode in ("RGBA", "LA"):
        background = Image.new("RGB", im.size, (128, 128, 128))
        background.paste(im.convert("RGBA"), mask=im.convert("RGBA").split()[-1])
        im = background
    return str(imagehash.phash(im.convert("L")))


def soda_table() -> pd.DataFrame:
    """One row per SODA photo. A photo can have a JPG (original), a PNG (background removed) or both."""
    rows = []
    for folder in sorted(p for p in SODA_DIR.iterdir() if p.is_dir() and not p.name.startswith(".")):
        variety = english_name(folder.name)
        if not variety:
            continue
        files = [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT]
        by_stem = {}
        for p in files:
            by_stem.setdefault(p.stem, {})[p.suffix.lower().replace("jpeg", "jpg")] = p
        for stem, parts in by_stem.items():
            jpg, png = parts.get(".jpg"), parts.get(".png")
            info = read_exif(jpg) if jpg else {"capture_time": None, "camera": None, "orientation": None,
                                                "width": None, "height": None}
            rows.append({
                "dataset": "SODA", "variety": variety, "folder": folder.name, "stem": stem,
                "jpg": str(jpg.relative_to(SODA_DIR)) if jpg else None,
                "png": str(png.relative_to(SODA_DIR)) if png else None,
                **info,
                "phash": photo_hash(jpg or png),
            })
    df = pd.DataFrame(rows).sort_values(["variety", "capture_time", "stem"], na_position="last")
    return df.reset_index(drop=True)


def aom_table() -> pd.DataFrame:
    """One row per photo of the 'Ajwa or Medjool' dataset."""
    rows = []
    for folder in sorted(p for p in (AOM_DIR / "AjwaOrMedjool").iterdir() if p.is_dir()):
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in IMAGE_EXT:
                continue
            info = read_exif(p) if p.suffix.lower() in (".jpg", ".jpeg") else {
                "capture_time": None, "camera": None, "orientation": None, "width": None, "height": None}
            rows.append({"dataset": "AjwaOrMedjool", "variety": folder.name, "folder": folder.name,
                         "stem": p.stem, "jpg": str(p.relative_to(AOM_DIR)), "png": None, **info,
                         "phash": photo_hash(p)})
    return pd.DataFrame(rows).sort_values(["variety", "capture_time", "stem"]).reset_index(drop=True)


def contact_sheet(paths, labels, out: Path, thumb=150, columns=10, title=""):
    """Grid of thumbnails with a short label under each one."""
    font = ImageFont.load_default(size=13)
    rows = int(np.ceil(len(paths) / columns))
    head = 28 if title else 0
    cell_h = thumb + 34
    sheet = Image.new("RGB", (columns * thumb, head + rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((6, 6), title, fill="black", font=ImageFont.load_default(size=16))
    for i, (path, label) in enumerate(zip(paths, labels)):
        im = open_upright(path).convert("RGBA")
        im.thumbnail((thumb - 6, thumb - 6))
        tile = Image.new("RGB", (thumb, thumb), (235, 235, 235))
        tile.paste(im, ((thumb - im.width) // 2, (thumb - im.height) // 2), im)
        x, y = (i % columns) * thumb, head + (i // columns) * cell_h
        sheet.paste(tile, (x, y))
        for j, line in enumerate(str(label).split("\n")[:2]):
            draw.text((x + 4, y + thumb + 2 + 15 * j), line, fill="black", font=font)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)
    return out
