import cv2
from src.speech import speak_text
from src.preprocessing import preprocess
from src.segmentation import segment
from src.recognize import load_model, recognize_characters
from src.rebuild_text import rebuild_text

image = cv2.imread("test_images/test_hello_world.png")

if image is None:
    raise FileNotFoundError("Test image not found")

processed = preprocess(image)
characters = segment(processed["deskewed"])

model = load_model()
recognized = recognize_characters(characters, model)

text = rebuild_text(recognized)

print("Characters detected:", len(characters))
print("Recognized text:", text)

speak_text(text)