"""Paths, pinned data/model versions and experiment settings shared by every script."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"                 # downloaded datasets (not in git)
PROCESSED = DATA / "processed"     # background-removed, cropped fruit images (not in git)
FEATURES = DATA / "features"       # cached feature arrays (not in git)
META = DATA / "metadata"           # audit tables and manual labels (in git)
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

# Pinned versions so every run uses exactly the same files
SODA_REPO = "gfbati/soda"
SODA_REVISION = "f6b1b2ad825c3b27cb333afcdb084d1ab72d4258"
AOM_REPO = "gfbati/AjwaOrMedjool"
AOM_REVISION = "7f7429c3624d39d1c69285ee11fc0a3f31b6025b"
DINO_MODEL = "facebook/dinov2-small"          # ViT-S/14
DINO_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"

SODA_DIR = RAW / "soda"
AOM_DIR = RAW / "ajwa_or_medjool"

# Experiment settings
SEEDS = [0, 1, 2, 3, 4]       # repeats of the outer cross-validation
OUTER_FOLDS = 4               # outer grouped CV (holds out whole dates); some varieties have only 4 dates
INNER_FOLDS = 3               # inner grouped CV (chooses hyperparameters)
PROCESSED_SIZE = 256          # longest side of the stored fruit crop
CROP_MARGIN = 0.05            # margin around the fruit when cropping
DINO_SIZE = 224               # DINOv2 input size (16 x 16 patches of 14 px)
BACKGROUND_GREY = (128, 128, 128)  # fruit is pasted on this colour for DINOv2


def english_name(folder_name: str) -> str:
    """'سكري جالكسي Sukari Galaxy' -> 'Sukari Galaxy' (SODA folders are Arabic + English)."""
    words = re.findall(r"[A-Za-z]+", folder_name)
    return " ".join(words)
