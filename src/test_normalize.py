import numpy as np
import matplotlib.pyplot as plt
import cv2

from normalize import normalize_char

# Load validation images and labels
X_val = np.load("dataset/processed/X_val.npy")
y_val = np.load("dataset/processed/y_val.npy")

characters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

# Characters we want to inspect
selected = ["0", "O", "o", "V", "v", "Z", "z"]

fig, axes = plt.subplots(3, len(selected), figsize=(15, 7))

for col, char in enumerate(selected):

    label = characters.index(char)

    # Find one image of this character
    index = np.where(y_val == label)[0][0]

    original = X_val[index]
    normalized = normalize_char(original)

    baseline = cv2.resize(original, (32, 32))

    axes[0, col].imshow(original, cmap="gray")
    axes[0, col].set_title(f"Original {char}")

    axes[1, col].imshow(baseline, cmap="gray")
    axes[1, col].set_title("Current method")

    axes[2, col].imshow(normalized, cmap="gray")
    axes[2, col].set_title("Normalized")

for row in range(3):
    axes[row, col].axis("off")

plt.tight_layout()
plt.show()