"""Predict the variety of one date photo with the final model (used by app.py and the demo notebook)."""
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps

from .config import MODELS
from .features import DinoEmbedder, lbp_histogram, lbp_hsv
from .preprocess import crop_to_fruit, fruit_rgba


class Predictor:
    def __init__(self, model_dir: Path = MODELS):
        self.info = json.loads((model_dir / "final_model.json").read_text())
        self.model = joblib.load(model_dir / "final_model.joblib")
        self.threshold = float(self.info["unsure_threshold"])
        key = self.info["feature_key"]
        if key == "A":
            self._features = lambda im: lbp_histogram(im)[None]
        elif key == "B":
            self._features = lambda im: lbp_hsv(im)[None]
        else:
            dino = DinoEmbedder(device="cpu")
            self._features = lambda im: dino([im])

    def cut_out(self, image: Image.Image) -> Image.Image:
        """Remove the background and crop to the fruit, exactly as for the training photos."""
        image = ImageOps.exif_transpose(image).convert("RGB")
        return crop_to_fruit(fruit_rgba(image), size=256)

    def __call__(self, image: Image.Image, top=3):
        fruit = self.cut_out(image)
        proba = self.model.predict_proba(self._features(fruit))[0]
        order = np.argsort(proba)[::-1][:top]
        ranked = [(str(self.model.classes_[i]), float(proba[i])) for i in order]
        return fruit, ranked, ranked[0][1] < self.threshold
