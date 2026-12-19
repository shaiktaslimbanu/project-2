import os
import pickle

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


DATA_DIR = "train_data"
MODEL_PATH = "soil_model.pkl"
IMAGE_SIZE = (64, 64)


def preprocess_image(image_path):
    """Read one image and convert it to the same features used by the app."""
    image = cv2.imread(image_path)
    if image is None:
        return None

    image = cv2.resize(image, IMAGE_SIZE)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    image = image.astype(np.float32) / 255.0
    return image.flatten()


X = []
y = []

print("Loading training images...")

for label in sorted(os.listdir(DATA_DIR)):
    folder = os.path.join(DATA_DIR, label)

    if not os.path.isdir(folder):
        continue

    for file_name in sorted(os.listdir(folder)):
        image_path = os.path.join(folder, file_name)
        features = preprocess_image(image_path)

        if features is not None:
            X.append(features)
            y.append(label)

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)

if len(X) == 0:
    raise ValueError("No valid images were found inside train_data.")

if len(np.unique(y)) < 2:
    raise ValueError("At least two soil-class folders are required.")

print(f"Valid images loaded: {len(X)}")
print(f"Soil classes: {', '.join(np.unique(y))}")

# Keep 30% of train_data unseen during training for a realistic validation test.
X_train, X_validation, y_train, y_validation = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y,
)

print("Training the regularized Random Forest model...")

# These limits reduce memorization and usually give a more realistic result.
model = RandomForestClassifier(
    n_estimators=75,
    max_depth=5,
    min_samples_split=8,
    min_samples_leaf=4,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

validation_predictions = model.predict(X_validation)
validation_accuracy = accuracy_score(y_validation, validation_predictions) * 100

print("\n=================================")
print(f"Validation Accuracy: {validation_accuracy:.2f}%")
print("=================================")
print("\nValidation Classification Report:")
print(classification_report(y_validation, validation_predictions, zero_division=0))

with open(MODEL_PATH, "wb") as model_file:
    pickle.dump(model, model_file)

print(f"Model saved successfully as {MODEL_PATH}")
print("Now run: python accuracy.py")