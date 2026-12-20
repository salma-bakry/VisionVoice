import numpy as np
import joblib

from skimage.feature import hog
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.normalize import normalize_char

# Load held-out test data
X_test = np.load("dataset/processed/X_test.npy", mmap_mode="r")
y_test = np.load("dataset/processed/y_test.npy")

# Load selected model
model = joblib.load("dataset/processed/ocr_svm_normalized.pkl")

# Extract features using the same normalization as training
print("Extracting normalized test features...")

features = []

for image in X_test:
    image = normalize_char(image)
    image = image.astype(np.float32) / 255.0

    feature = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    features.append(feature)

X_test_hog = np.asarray(features, dtype=np.float32)

# Predict
print("Evaluating final model...")
y_pred = model.predict(X_test_hog)

# Calculate final metrics
accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\nFinal Test Results")
print("Test samples:", len(y_test))
print("Feature shape:", X_test_hog.shape)
print(f"Test Accuracy: {accuracy:.2%}")
print(f"Macro F1: {macro_f1:.4f}")

characters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

report = classification_report(
    y_test,
    y_pred,
    labels=np.arange(62),
    target_names=list(characters),
    zero_division=0
)

print(report)

# Save results for the report
with open("dataset/processed/final_test_report.txt", "w", encoding="utf-8") as f:
    f.write(f"Test Accuracy: {accuracy:.2%}\n")
    f.write(f"Macro F1: {macro_f1:.4f}\n\n")
    f.write(report)

print("Final report saved!")