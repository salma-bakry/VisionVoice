
import os
import cv2
import matplotlib.pyplot as plt

DATASET_PATH = "dataset/raw/English/Fnt"

# Check dataset
classes = sorted(os.listdir(DATASET_PATH))

print("Number of classes:", len(classes))

# Count images
total_images = 0

for class_name in classes:
    folder = os.path.join(DATASET_PATH, class_name)
    images = [f for f in os.listdir(folder) if f.endswith(".png")]
    total_images += len(images)

print("Total images:", total_images)

# Display sample images
fig, axes = plt.subplots(7, 9, figsize=(18, 14))

for i, ax in enumerate(axes.flat):
    if i < len(classes):
        folder = os.path.join(DATASET_PATH, classes[i])
        filename = sorted(os.listdir(folder))[0]

        image_path = os.path.join(folder, filename)
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        ax.imshow(image, cmap="gray")
        ax.set_title(classes[i])
        ax.axis("off")
    else:
        ax.axis("off")

plt.tight_layout()
plt.show()
