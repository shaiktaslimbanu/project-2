from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from deep_translator import GoogleTranslator
from gtts import gTTS
import os
import random
import time
import cv2
import numpy as np
import pickle

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = "soil_model.pkl"

LANGUAGES = {
    "en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil",
    "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi",
    "bn": "Bengali", "gu": "Gujarati", "pa": "Punjabi",
    "ur": "Urdu", "or": "Odia", "as": "Assamese",
    "ne": "Nepali", "si": "Sinhala", "ar": "Arabic",
    "fr": "French", "es": "Spanish", "de": "German",
    "it": "Italian", "pt": "Portuguese", "ru": "Russian",
    "ja": "Japanese", "ko": "Korean", "zh-CN": "Chinese",
    "id": "Indonesian"
}

soil_data = {
    "Red Soil": [
        {"crop": "Groundnut", "moisture": "40%", "water": "20 Liters/day"},
        {"crop": "Cotton", "moisture": "45%", "water": "25 Liters/day"},
        {"crop": "Millets", "moisture": "35%", "water": "15 Liters/day"},
        {"crop": "Pulses", "moisture": "42%", "water": "18 Liters/day"},
        {"crop": "Maize", "moisture": "50%", "water": "30 Liters/day"},
        {"crop": "Tomato", "moisture": "60%", "water": "40 Liters/day"},
        {"crop": "Chilli", "moisture": "55%", "water": "35 Liters/day"},
        {"crop": "Onion", "moisture": "50%", "water": "25 Liters/day"},
        {"crop": "Potato", "moisture": "58%", "water": "38 Liters/day"},
        {"crop": "Sunflower", "moisture": "45%", "water": "22 Liters/day"}
    ],

    "Black Soil": [
        {"crop": "Cotton", "moisture": "65%", "water": "40 Liters/day"},
        {"crop": "Soybean", "moisture": "60%", "water": "35 Liters/day"},
        {"crop": "Wheat", "moisture": "55%", "water": "30 Liters/day"},
        {"crop": "Sugarcane", "moisture": "70%", "water": "60 Liters/day"},
        {"crop": "Sunflower", "moisture": "50%", "water": "28 Liters/day"},
        {"crop": "Maize", "moisture": "55%", "water": "32 Liters/day"},
        {"crop": "Groundnut", "moisture": "45%", "water": "22 Liters/day"},
        {"crop": "Tomato", "moisture": "60%", "water": "40 Liters/day"},
        {"crop": "Potato", "moisture": "58%", "water": "38 Liters/day"},
        {"crop": "Onion", "moisture": "50%", "water": "25 Liters/day"}
    ],

    "Clay Soil": [
        {"crop": "Rice", "moisture": "80%", "water": "50 Liters/day"},
        {"crop": "Beans", "moisture": "70%", "water": "35 Liters/day"},
        {"crop": "Cabbage", "moisture": "65%", "water": "30 Liters/day"},
        {"crop": "Peas", "moisture": "68%", "water": "32 Liters/day"},
        {"crop": "Broccoli", "moisture": "70%", "water": "34 Liters/day"},
        {"crop": "Spinach", "moisture": "72%", "water": "36 Liters/day"},
        {"crop": "Cauliflower", "moisture": "66%", "water": "31 Liters/day"},
        {"crop": "Rice Hybrid", "moisture": "82%", "water": "52 Liters/day"}
    ],

    "Alluvial Soil": [
        {"crop": "Wheat", "moisture": "55%", "water": "35 Liters/day"},
        {"crop": "Rice", "moisture": "75%", "water": "55 Liters/day"},
        {"crop": "Banana", "moisture": "80%", "water": "70 Liters/day"},
        {"crop": "Papaya", "moisture": "65%", "water": "45 Liters/day"},
        {"crop": "Maize", "moisture": "50%", "water": "30 Liters/day"},
        {"crop": "Mango", "moisture": "60%", "water": "40 Liters/day"},
        {"crop": "Guava", "moisture": "58%", "water": "38 Liters/day"},
        {"crop": "Orange", "moisture": "62%", "water": "42 Liters/day"}
    ]
}


def load_model():
    if not os.path.exists(MODEL_PATH):
        print("Model not found:", MODEL_PATH)
        return None

    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def translate_text(text, lang):
    try:
        if not lang or lang == "en":
            return text

        return GoogleTranslator(
            source="auto",
            target=lang
        ).translate(text)

    except Exception as e:
        print("Translation Error:", e)
        return text


def preprocess_image_for_model(image):
    image = cv2.resize(image, (64, 64))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    image = image / 255.0
    features = image.flatten().reshape(1, -1)
    return features


def normalize_prediction(prediction):
    prediction = str(prediction).strip().lower()

    if "red" in prediction:
        return "Red Soil"
    elif "black" in prediction:
        return "Black Soil"
    elif "clay" in prediction:
        return "Clay Soil"
    elif "alluvial" in prediction:
        return "Alluvial Soil"
    else:
        return "Alluvial Soil"


def detect_soil_from_image(image_path):
    model = load_model()

    if model is None:
        return "Alluvial Soil"

    image = cv2.imread(image_path)

    if image is None:
        return "Alluvial Soil"

    features = preprocess_image_for_model(image)

    prediction = model.predict(features)[0]

    soil_name = normalize_prediction(prediction)

    print("MODEL PREDICTION:", prediction, "=>", soil_name)

    return soil_name


def detect_soil_from_video(video_path):
    model = load_model()

    if model is None:
        return "Alluvial Soil"

    cap = cv2.VideoCapture(video_path)

    predictions = []
    frame_count = 0

    while frame_count < 15:
        success, frame = cap.read()

        if not success or frame is None:
            break

        try:
            features = preprocess_image_for_model(frame)
            prediction = model.predict(features)[0]
            soil_name = normalize_prediction(prediction)
            predictions.append(soil_name)
        except Exception as e:
            print("Video frame prediction error:", e)

        frame_count += 1

    cap.release()

    if not predictions:
        return "Alluvial Soil"

    final_prediction = max(set(predictions), key=predictions.count)

    print("VIDEO PREDICTIONS:", predictions)
    print("FINAL VIDEO PREDICTION:", final_prediction)

    return final_prediction


def create_result_text(soil_name, crop_data):
    return f"""Soil Type: {soil_name}

Recommended Crop: {crop_data['crop']}

Moisture: {crop_data['moisture']}

Water Requirement: {crop_data['water']}"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    file_path = None
    file_type = None
    selected_language = "en"

    if request.method == "POST":
        selected_language = request.form.get("language", "en")
        uploaded_file = request.files.get("file")

        if uploaded_file and uploaded_file.filename != "":
            filename = secure_filename(uploaded_file.filename)

            save_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )

            uploaded_file.save(save_path)

            file_path = save_path.replace("\\", "/")
            extension = filename.split(".")[-1].lower()

            if extension in ["jpg", "jpeg", "png", "webp"]:
                file_type = "image"
                soil_name = detect_soil_from_image(save_path)

            elif extension in ["mp4", "avi", "mov", "mkv"]:
                file_type = "video"
                soil_name = detect_soil_from_video(save_path)

            else:
                soil_name = "Alluvial Soil"

            crop_data = random.choice(soil_data[soil_name])

            english_text = create_result_text(
                soil_name,
                crop_data
            )

            translated_text = translate_text(
                english_text,
                selected_language
            )

            result = {
                "soil": soil_name,
                "crop": crop_data["crop"],
                "moisture": crop_data["moisture"],
                "water": crop_data["water"],
                "translated": translated_text
            }

    return render_template(
        "index.html",
        result=result,
        file_path=file_path,
        file_type=file_type,
        selected_language=selected_language,
        languages=LANGUAGES
    )


@app.route("/voice_assistant", methods=["POST"])
def voice_assistant():
    data = request.get_json()

    farmer_question = data.get("question", "").lower()
    language = data.get("language", "en")

    found_soil = None

    for soil_name in soil_data.keys():
        if soil_name.lower() in farmer_question:
            found_soil = soil_name
            break

    if not found_soil:
        message = "Soil not found. Please say red soil, black soil, clay soil, or alluvial soil."

        return jsonify({
            "success": False,
            "answer": translate_text(message, language)
        })

    crops = soil_data[found_soil]

    english_answer = f"Soil Type: {found_soil}\n\n"
    english_answer += "Recommended crops with moisture and water requirement:\n\n"

    for index, crop in enumerate(crops, start=1):
        english_answer += (
            f"{index}. Crop: {crop['crop']}, "
            f"Moisture: {crop['moisture']}, "
            f"Water Requirement: {crop['water']}\n"
        )

    translated_answer = translate_text(
        english_answer,
        language
    )

    return jsonify({
        "success": True,
        "soil": found_soil,
        "answer": translated_answer
    })


@app.route("/speak", methods=["POST"])
def speak():
    data = request.get_json()

    text = data.get("text", "")
    language = data.get("language", "en")

    try:
        filename = f"speech_{int(time.time())}.mp3"

        audio_path = os.path.join(
            "static",
            filename
        )

        tts = gTTS(
            text=text,
            lang=language
        )

        tts.save(audio_path)

        return jsonify({
            "success": True,
            "audio": "/" + audio_path.replace("\\", "/")
        })

    except Exception as e:
        print("TTS Error:", e)

        return jsonify({
            "success": False,
            "error": "Speaker not working"
        })


if __name__ == "__main__":
    app.run(debug=True)