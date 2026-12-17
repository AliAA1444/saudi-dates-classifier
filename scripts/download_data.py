"""Download the datasets into data/raw/. No Hugging Face account or token is needed.

SODA (13 varieties, CC-BY-4.0): https://huggingface.co/datasets/gfbati/soda
Ajwa or Medjool (CC-BY-4.0):     https://huggingface.co/datasets/gfbati/AjwaOrMedjool

Only the image folders are downloaded: SODA about 1.6 GB, Ajwa-or-Medjool about 0.3 GB.
Ajwa-or-Medjool is only used to show that it repeats SODA photos (see DECISIONS.md);
add --skip-aom to leave it out.
Run from the repository root:  python scripts/download_data.py
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import AOM_DIR, AOM_REPO, AOM_REVISION, SODA_DIR, SODA_REPO, SODA_REVISION  # noqa: E402


def main():
    print("Downloading SODA images (13 varieties, about 1.6 GB) ...")
    snapshot_download(SODA_REPO, repo_type="dataset", revision=SODA_REVISION, local_dir=SODA_DIR,
                      token=False, allow_patterns=["*.jpg", "*.JPG", "*.jpeg", "*.png", "*.PNG", "README.md"],
                      max_workers=8)
    if "--skip-aom" not in sys.argv:
        print("Downloading Ajwa or Medjool images (about 0.3 GB) ...")
        snapshot_download(AOM_REPO, repo_type="dataset", revision=AOM_REVISION, local_dir=AOM_DIR,
                          token=False, allow_patterns=["AjwaOrMedjool/*", "README.md"], max_workers=8)
    for d in (p for p in (SODA_DIR, AOM_DIR) if p.exists()):
        files = [p for p in d.rglob("*") if p.is_file() and ".cache" not in p.parts]
        print(f"{d}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
