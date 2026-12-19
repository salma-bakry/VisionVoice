# Part 1 — Imports

import numpy as np
import joblib  # saves the trained model

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Part 2 — Load our training and validation data

X_train = np.load("dataset/processed/X_train_hog.npy")
y_train = np.load("dataset/processed/y_train.npy")

X_val = np.load("dataset/processed/X_val_hog.npy")
y_val = np.load("dataset/processed/y_val.npy")

print("Training features:", X_train.shape)
print("Training labels:", y_train.shape)

print("Validation features:", X_val.shape)
print("Validation labels:", y_val.shape)


# Part 3 — Create and train our SVM

model = SVC(
    kernel="rbf", # separate classes using nonlinear boundaries.
    C=10,
    gamma="scale",
    decision_function_shape="ovo"
)

print("\nTraining SVM model...")

model.fit(X_train, y_train)

print("Training completed!")


# Part 4 — Evaluate using validation data

print("\nEvaluating on validation dataset...")

y_pred = model.predict(X_val)

accuracy = accuracy_score(y_val, y_pred)

print("Validation Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_val, y_pred))


# Part 5 — Save our trained model

joblib.dump(model, "dataset/processed/ocr_svm_model.pkl")

print("\nModel saved successfully!")
