import cv2
import numpy as np

from skimage.feature import hog
from src.normalize import normalize_char

PATH = "dataset/processed"


def process_split(split):

    print(f"\nProcessing {split}...")

    images = np.load(
        f"{PATH}/X_{split}.npy",
        mmap_mode="r"
    )

    features = np.empty(
        (len(images), 324),
        dtype=np.float32
    )

    for i, image in enumerate(images):

        normalized = normalize_char(image)

        normalized = normalized.astype(
            np.float32
        ) / 255.0

        features[i] = hog(
            normalized,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True
        )

    np.save(
        f"{PATH}/X_{split}_hog_normalized.npy",
        features
    )

    print("Features:", features.shape)


process_split("train")
process_split("val")

print("\nNormalized HOG extraction completed!")