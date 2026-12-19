
import cv2
from src.preprocessing import preprocess

# Read original image
image = cv2.imread("test_images/test_hello_world.png")

if image is None:
    raise FileNotFoundError("Test image could not be found.")

# Run preprocessing
results = preprocess(image, denoising="median")

# Save every stage
for name, output in results.items():
    filename = f"test_images/{name}.png"
    cv2.imwrite(filename, output)
    print(f"Saved: {filename}")

print("Preprocessing completed successfully!")
