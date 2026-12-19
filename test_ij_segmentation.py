
import cv2
from src.preprocessing import preprocess
from src.segmentation import segment

image = cv2.imread("test_images/test_ij.png")

if image is None:
    raise FileNotFoundError("Could not find test_ij.png")

results = preprocess(image, denoising="none")
binary_image = results["deskewed"]

characters = segment(binary_image)

print("Characters detected:", len(characters))

for i, character in enumerate(characters):
    filename = f"test_images/ij_character_{i + 1}.png"
    cv2.imwrite(filename, character["crop"])
    print(f"Saved: {filename}, Box: {character['box']}")

print("i/j segmentation test finished!")
