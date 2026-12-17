"""Background removal, crop to the fruit, one consistent size.

Every photo goes through rembg (u2net), the tool SODA used for its own background-removed PNGs.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .audit import open_upright
from .config import CROP_MARGIN, PROCESSED_SIZE


@lru_cache(maxsize=1)
def _rembg_session():
    from rembg import new_session  # imported here: rembg loads a 176 MB model on first use
    return new_session("u2net")


def remove_background(image: Image.Image) -> Image.Image:
    """RGBA image with a transparent background (rembg, u2net model)."""
    from rembg import remove
    return remove(image.convert("RGB"), session=_rembg_session()).convert("RGBA")


def keep_main_object(rgba: Image.Image) -> Image.Image:
    """Keep only the largest opaque region (drops small specks that rembg sometimes leaves)."""
    arr = np.array(rgba)
    solid = arr[..., 3] > 127
    labels, n = ndimage.label(solid)
    if n > 1:
        sizes = ndimage.sum(solid, labels, range(1, n + 1))
        main = labels == (int(np.argmax(sizes)) + 1)
        # also keep soft edge pixels next to the main region
        arr[..., 3] = np.where(ndimage.binary_dilation(main, iterations=3), arr[..., 3], 0)
    return Image.fromarray(arr, "RGBA")


def crop_to_fruit(rgba: Image.Image, margin=CROP_MARGIN, size=PROCESSED_SIZE) -> Image.Image:
    """Crop to the fruit with a small margin, then resize so the longest side is `size` px."""
    rgba = keep_main_object(rgba)
    alpha = np.array(rgba)[..., 3] > 127
    ys, xs = np.nonzero(alpha)
    if len(xs) == 0:
        raise ValueError("no fruit found (empty mask)")
    pad = int(round(margin * max(np.ptp(xs) + 1, np.ptp(ys) + 1)))
    box = (max(0, xs.min() - pad), max(0, ys.min() - pad),
           min(rgba.width, xs.max() + 1 + pad), min(rgba.height, ys.max() + 1 + pad))
    crop = rgba.crop(box)
    scale = size / max(crop.size)
    return crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)


def fruit_rgba(image: Image.Image, first_pass_size=1024, context=0.6) -> Image.Image:
    """Background-removed fruit, same size as `image` (RGBA, transparent background).

    Two passes, because the fruit is often small in the frame and u2net works at 320 x 320:
    1. rembg on a reduced copy of the whole photo, only to find where the fruit is;
    2. rembg again on a full-resolution crop around the fruit (plus `context` margin) for a sharp mask.
    Every photo goes through this same function, even when SODA ships a PNG. SODA has PNGs for
    some sessions only, so mixing mask sources would make the mask source a hint about the class.
    SODA's PNGs are only used to check our masks (mask_iou).
    """
    image = image.convert("RGB")
    small = image.copy()
    small.thumbnail((first_pass_size, first_pass_size))
    alpha = np.asarray(keep_main_object(remove_background(small)))[..., 3] > 127
    if alpha.sum() < 20:  # nothing found: fall back to one pass on the full photo
        return keep_main_object(remove_background(image))
    ys, xs = np.nonzero(alpha)
    sx, sy = image.width / small.width, image.height / small.height
    w, h = (np.ptp(xs) + 1) * sx, (np.ptp(ys) + 1) * sy
    pad = context * max(w, h)
    box = (int(max(0, xs.min() * sx - pad)), int(max(0, ys.min() * sy - pad)),
           int(min(image.width, (xs.max() + 1) * sx + pad)), int(min(image.height, (ys.max() + 1) * sy + pad)))
    cut = keep_main_object(remove_background(image.crop(box)))
    full = Image.new("RGBA", image.size, (0, 0, 0, 0))
    full.paste(cut, box[:2])
    return full


def fruit_from_photo(path: Path) -> Image.Image:
    """Background-removed fruit for a photo file, the right way up."""
    return fruit_rgba(open_upright(path))


def mask_iou(a: Image.Image, b: Image.Image) -> float:
    """Overlap of two fruit masks (after resizing b to a), used to compare rembg with SODA's PNGs."""
    ma = np.array(a.convert("RGBA"))[..., 3] > 127
    mb = np.array(b.convert("RGBA").resize(a.size, Image.NEAREST))[..., 3] > 127
    union = np.logical_or(ma, mb).sum()
    return float(np.logical_and(ma, mb).sum() / union) if union else 0.0
