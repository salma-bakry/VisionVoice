import numpy as np
import joblib

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Part 1 — Load normalized HOG features
X_train = np.load("dataset/processed/X_train_hog_normalized.npy")
y_train = np.load("dataset/processed/y_train.npy")

X_val = np.load("dataset/processed/X_val_hog_normalized.npy")
y_val = np.load("dataset/processed/y_val.npy")

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)

# Part 2 — Create the SVM
model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    decision_function_shape="ovo"
)

print("\nTraining normalized SVM...")
model.fit(X_train, y_train)

print("Training completed!")

# Part 3 — Evaluate on validation data
print("\nEvaluating...")

y_pred = model.predict(X_val)

accuracy = accuracy_score(y_val, y_pred)

print(f"Validation Accuracy: {accuracy:.2%}")
print("\nClassification Report:")

characters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

print(classification_report(
    y_val,
    y_pred,
    labels=np.arange(62),
    target_names=list(characters),
    zero_division=0
))

# Part 4 — Save the new model separately
joblib.dump(model, "dataset/processed/ocr_svm_normalized.pkl")

print("Normalized model saved successfully!")