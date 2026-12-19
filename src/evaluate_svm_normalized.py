# Part 1 — Imports

import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# Part 2 — Load the trained model and validation data

model = joblib.load("dataset/processed/ocr_svm_normalized.pkl")

X_val = np.load("dataset/processed/X_val_hog_normalized.npy")
y_val = np.load("dataset/processed/y_val.npy")


# Part 3 — Make predictions

print("Predicting validation characters...")

y_pred = model.predict(X_val)


# Part 4 — Create the confusion matrix

characters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

cm = confusion_matrix(y_val, y_pred, labels=np.arange(62))


# Part 5 — Find the most common mistakes

errors = cm.copy()

np.fill_diagonal(errors, 0)

print("\nTop 15 classification mistakes:")

for i in np.argsort(errors.ravel())[::-1][:15]:

    actual, predicted = np.unravel_index(i, errors.shape)

    print(
        f"{characters[actual]} -> {characters[predicted]}: "
        f"{errors[actual, predicted]}"
    )


# Part 6 — Display the confusion matrix

fig, ax = plt.subplots(figsize=(20, 20))

ConfusionMatrixDisplay(
    cm,
    display_labels=list(characters)
).plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation="vertical",
    colorbar=False,
    include_values=False
)

plt.title("SVM Confusion Matrix — Validation Set")

plt.tight_layout()

plt.savefig("dataset/processed/svm_confusion_matrix_normalized.png", dpi=150)

plt.show()