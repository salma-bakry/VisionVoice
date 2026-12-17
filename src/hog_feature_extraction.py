# Part 1 — Imports and configuration

import cv2
import numpy as np

from skimage.feature import hog

INPUT_PATH = "dataset/processed"
OUTPUT_PATH = "dataset/processed"


# Part 2 — Create the feature extraction function


def extract_hog_features(images):

    features = np.empty((len(images), 324), dtype=np.float32)

    for i, image in enumerate(images):

        # Resize image
        image = cv2.resize(image, (32, 32))

        # Convert pixel values to range 0-1
        image = image.astype(np.float32) / 255.0

        # Extract HOG features
        hog_features = hog(
            image,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True
        )

        features[i] = hog_features

    return features


# Part 3 — Process and save our three datasets


def process_dataset(split_name):

    print(f"\nProcessing {split_name} dataset...")

    # Load original images
    images = np.load(
        f"{INPUT_PATH}/X_{split_name}.npy"
    )

    # Extract HOG features
    features = extract_hog_features(images)

    # Save extracted features
    np.save(
        f"{OUTPUT_PATH}/X_{split_name}_hog.npy",
        features
    )

    print("Original images:", len(images))
    print("Extracted features:", features.shape)

    del images
    del features


# Process all three datasets
process_dataset("train")
process_dataset("val")
process_dataset("test")

print("\nHOG feature extraction completed!")
