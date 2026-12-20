from pathlib import Path

import joblib
import numpy as np
from skimage.feature import hog

from .normalize import normalize_char

CHARACTERS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "dataset/processed/ocr_svm_normalized.pkl"
)


def recognize_characters(items, model):
    if not items:
        return []

    features = []

    for item in items:
        image = normalize_char(item["crop"])
        image = image.astype(np.float32) / 255.0

        feature = hog(
            image,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True
        )

        features.append(feature)

    predictions = model.predict(np.asarray(features))

    return [
        {
            "char": CHARACTERS[int(label)],
            "box": item["box"]
        }
        for item, label in zip(items, predictions)
    ]


def load_model():
    return joblib.load(MODEL_PATH)