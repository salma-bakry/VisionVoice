import numpy as np

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

# Load normalized features
X_train = np.load("dataset/processed/X_train_hog_normalized.npy")
y_train = np.load("dataset/processed/y_train.npy")

X_val = np.load("dataset/processed/X_val_hog_normalized.npy")
y_val = np.load("dataset/processed/y_val.npy")

# Change only C
model = SVC(
    kernel="rbf",
    C=100,
    gamma="scale",
    decision_function_shape="ovo"
)

print("Training with C=100...")
model.fit(X_train, y_train)

print("Evaluating...")
y_pred = model.predict(X_val)

print(f"Validation Accuracy: {accuracy_score(y_val, y_pred):.2%}")
print(f"Macro F1: {f1_score(y_val, y_pred, average='macro'):.4f}")