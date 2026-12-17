import os
import cv2
import matplotlib.pyplot as plt

DATASET_PATH = "dataset/raw/English/Fnt"

# Character mapping
characters = (
    list("0123456789")
    + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    + list("abcdefghijklmnopqrstuvwxyz")
)

# Display one sample from each class
fig, axes = plt.subplots(7, 9, figsize=(15, 13))
axes = axes.flatten()

for i in range(62):
    folder_name = f"Sample{i + 1:03d}"
    folder_path = os.path.join(DATASET_PATH, folder_name)

    images = sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith(".png")
    ])

    image_path = os.path.join(folder_path, images[0])
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    axes[i].imshow(image, cmap="gray")
    axes[i].set_title(f"{characters[i]} ({folder_name})")
    axes[i].axis("off")

# Hide unused plots
for i in range(62, len(axes)):
    axes[i].axis("off")

plt.tight_layout()
plt.show()

print("Total classes:", len(characters))
print("Total expected images:", 62 * 1016)
print("Label mapping verified visually.")
