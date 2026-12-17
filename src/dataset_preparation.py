# Part 1: Imports and configuration

import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split

DATASET_PATH = "dataset/raw/English/Fnt"
OUTPUT_PATH = "dataset/processed"

# Part 2: Character mapping

characters = (
    list("0123456789")
    + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    + list("abcdefghijklmnopqrstuvwxyz")
)


images = []
labels = []

for i, character in enumerate(characters):

    folder_name = f"Sample{i + 1:03d}"
    folder_path = os.path.join(DATASET_PATH, folder_name)

    for filename in os.listdir(folder_path):

        if filename.lower().endswith(".png"):

            image_path = os.path.join(folder_path, filename)

            image = cv2.imread(
                image_path,
                cv2.IMREAD_GRAYSCALE
            )

            if image is not None:
                images.append(image)
                labels.append(i)


# Step 3 — Split the dataset

X = np.array(images)
y = np.array(labels)

print("Total images:", len(X))
print("Image shape:", X[0].shape)

# First split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Second split: 15% validation, 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


# Step 4 — Save the datasets
os.makedirs(OUTPUT_PATH, exist_ok=True)

np.save(f"{OUTPUT_PATH}/X_train.npy", X_train)
np.save(f"{OUTPUT_PATH}/y_train.npy", y_train)

np.save(f"{OUTPUT_PATH}/X_val.npy", X_val)
np.save(f"{OUTPUT_PATH}/y_val.npy", y_val)

np.save(f"{OUTPUT_PATH}/X_test.npy", X_test)
np.save(f"{OUTPUT_PATH}/y_test.npy", y_test)

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

print("Dataset preparation completed!")
