import cv2
import pickle
import numpy as np
import os
from collections import Counter

model = pickle.load(open("soil_model.pkl", "rb"))

def predict_frame(frame):

    frame = cv2.resize(frame, (64, 64))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    frame = frame / 255.0

    frame = frame.flatten().reshape(1, -1)

    prediction = model.predict(frame)

    return prediction[0]


def predict_soil(filepath):

    ext = os.path.splitext(filepath)[1].lower()

    # IMAGE
    if ext in [".jpg", ".jpeg", ".png", ".bmp"]:

        img = cv2.imread(filepath)

        if img is None:
            return "Unknown"

        return predict_frame(img)

    # VIDEO
    elif ext in [".mp4", ".avi", ".mov", ".mkv"]:

        cap = cv2.VideoCapture(filepath)

        predictions = []

        frame_count = 0

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1

            # Analyze every 20th frame
            if frame_count % 20 == 0:

                soil = predict_frame(frame)

                predictions.append(soil)

        cap.release()

        if len(predictions) == 0:
            return "Unknown"

        final_soil = Counter(predictions).most_common(1)[0][0]

        return final_soil

    return "Unknown"