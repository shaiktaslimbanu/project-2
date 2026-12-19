import os
import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

MODEL_PATH = "soil_model.pkl"
TEST_FOLDER = "test_data"

model = joblib.load(MODEL_PATH)

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (64, 64))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    img = img / 255.0
    img = img.flatten()
    return img

y_true = []
y_pred = []

for soil_name in os.listdir(TEST_FOLDER):
    soil_path = os.path.join(TEST_FOLDER, soil_name)

    if os.path.isdir(soil_path):
        for img_name in os.listdir(soil_path):
            img_path = os.path.join(soil_path, img_name)

            try:
                features = preprocess_image(img_path)
                prediction = model.predict([features])[0]

                y_true.append(soil_name)
                y_pred.append(prediction)

            except:
                pass

accuracy = accuracy_score(y_true, y_pred) * 100

print("=================================")
print(f"Model Accuracy: {accuracy:.2f}%")
print("=================================")

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))