"""The three feature sets, computed on the same processed fruit images.

A. v1 baseline: uniform LBP (P=16, R=2) on a 128 px image, fruit pixels only, edge band removed.
B. A + HSV colour histogram of the fruit pixels.
C. Frozen DINOv2 ViT-S/14 embedding (CLS token + mean of patch tokens), no fine-tuning.

Augmentation = the 8 rotations/flips of a square grid (dihedral group). Features are computed
for every variant; the evaluation adds the extra variants to TRAINING folds only.
"""
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import feature

from .config import BACKGROUND_GREY, DINO_MODEL, DINO_REVISION, DINO_SIZE

LBP_P, LBP_R, LBP_SIZE = 16, 2, 128
HSV_BINS = (16, 8, 8)

# variant 0 is the original image; 1-7 are the extra training-only variants
TRANSFORMS = [
    None,
    Image.Transpose.ROTATE_90,
    Image.Transpose.ROTATE_180,
    Image.Transpose.ROTATE_270,
    Image.Transpose.FLIP_LEFT_RIGHT,
    Image.Transpose.FLIP_TOP_BOTTOM,
    Image.Transpose.TRANSPOSE,
    Image.Transpose.TRANSVERSE,
]


def variant(rgba: Image.Image, k: int) -> Image.Image:
    return rgba if TRANSFORMS[k] is None else rgba.transpose(TRANSFORMS[k])


def _resize_longest(rgba: Image.Image, size: int) -> Image.Image:
    scale = size / max(rgba.size)
    return rgba.resize((max(1, round(rgba.width * scale)), max(1, round(rgba.height * scale))), Image.LANCZOS)


def lbp_histogram(rgba: Image.Image, P=LBP_P, R=LBP_R, size=LBP_SIZE) -> np.ndarray:
    """Feature A, same code as v1: normalised uniform-LBP histogram of fruit pixels, edge removed."""
    im = _resize_longest(rgba.convert("RGBA"), size)
    arr = np.asarray(im)
    alpha = arr[..., 3] > 127
    gray = np.asarray(Image.fromarray(arr[..., :3]).convert("L"))
    codes = feature.local_binary_pattern(gray, P, R, method="uniform")
    inner = ndimage.binary_erosion(alpha, iterations=R + 2)
    if inner.sum() < 50:
        inner = alpha
    hist, _ = np.histogram(codes[inner], bins=P + 2, range=(0, P + 2))
    return hist / max(hist.sum(), 1)


def hsv_histogram(rgba: Image.Image, size=LBP_SIZE, bins=HSV_BINS) -> np.ndarray:
    """Normalised H, S and V histograms of fruit pixels (edge pixels left out)."""
    im = _resize_longest(rgba.convert("RGBA"), size)
    arr = np.asarray(im)
    inner = ndimage.binary_erosion(arr[..., 3] > 127, iterations=2)
    if inner.sum() < 50:
        inner = arr[..., 3] > 127
    hsv = np.asarray(Image.fromarray(arr[..., :3]).convert("HSV"))
    parts = []
    for channel, n in zip(range(3), bins):
        h, _ = np.histogram(hsv[..., channel][inner], bins=n, range=(0, 256))
        parts.append(h / max(h.sum(), 1))
    return np.concatenate(parts)


def lbp_hsv(rgba: Image.Image) -> np.ndarray:
    """Feature B: LBP (18 bins) + HSV (32 bins)."""
    return np.concatenate([lbp_histogram(rgba), hsv_histogram(rgba)])


def dino_input(rgba: Image.Image) -> np.ndarray:
    """Fruit on a plain grey square, resized to 224 px, normalised like ImageNet (as DINOv2 expects)."""
    rgba = rgba.convert("RGBA")
    side = max(rgba.size)
    canvas = Image.new("RGB", (side, side), BACKGROUND_GREY)
    canvas.paste(rgba, ((side - rgba.width) // 2, (side - rgba.height) // 2), rgba)
    canvas = canvas.resize((DINO_SIZE, DINO_SIZE), Image.BICUBIC)
    x = np.asarray(canvas, dtype=np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return x.transpose(2, 0, 1)


class DinoEmbedder:
    """Frozen DINOv2 ViT-S/14. Returns CLS token + mean patch token (384 + 384 = 768 values)."""

    def __init__(self, device="cpu"):
        import torch
        from transformers import AutoModel
        torch.manual_seed(0)
        self.torch = torch
        self.device = device
        self.model = AutoModel.from_pretrained(DINO_MODEL, revision=DINO_REVISION,
                                               use_safetensors=True).eval().to(device)

    def __call__(self, images, batch_size=32) -> np.ndarray:
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(images), batch_size):
                batch = np.stack([dino_input(im) for im in images[i:i + batch_size]])
                tokens = self.model(pixel_values=self.torch.from_numpy(batch).to(self.device)).last_hidden_state
                emb = self.torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=1)
                out.append(emb.float().cpu().numpy())
        return np.concatenate(out)
