
import cv2
from src.preprocessing import preprocess
from src.segmentation import segment

image = cv2.imread("test_images/test_hello_world.png")

if image is None:
    raise FileNotFoundError("HELLO WORLD test image not found.")

results = preprocess(image, denoising="none")
binary_image = results["deskewed"]

characters = segment(binary_image)

print("Test image: HELLO WORLD")
print("Characters detected:", len(characters))

for i, character in enumerate(characters):
    filename = f"test_images/hello_character_{i + 1}.png"
    cv2.imwrite(filename, character["crop"])
    print(f"Saved: {filename}")

print("HELLO WORLD test finished!")
