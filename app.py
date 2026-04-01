from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
import logging
from flask_cors import CORS
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("MangoClassifier")
logger.info(f"TensorFlow version: {tf.__version__}")

MODEL_PATH = r"D:\Project mango\Amberlytics-20250918T144332Z-1-001\Amberlytics\models\model_main.h5"
logger.info(f"Model path being used: {MODEL_PATH}")
IMAGE_SIZE = (128, 128)
MANGO_CLASSES = [
    "Alphonso", "Ambika", "Banganpalli", "Amrapali", "Chausa", "Dasheri",
    "Himsagar", "Kesar", "Langra", "Malgova", "Mallika", "Neelam",
    "Raspuri", "Totapuri", "Vanraj"
]

CITY_PRICE_MULTIPLIERS = {
    "Mumbai": 1.26, "Pune": 1.14, "Nagpur": 0.90, "Thane": 1.16, "Navi Mumbai": 1.15,
    "Kalyan-Dombivli": 1.12, "Vasai-Virar": 1.08, "Aurangabad": 1.05, "Solapur": 0.95,
    "Nashik": 1.06, "Kolhapur": 1.08, "Sangli": 1.04, "Jalgaon": 0.85, "Amravati": 0.88,
    "Nanded-Waghala": 0.80, "Malegaon": 0.88, "Akola": 0.86, "Latur": 0.94, "Dhule": 0.88,
    "Ahmednagar": 0.92, "Chandrapur": 0.75, "Parbhani": 0.78, "Ichalkaranji": 0.85,
    "Jalna": 0.80, "Ambernath": 1.08, "Bhusawal": 0.84, "Panvel": 1.15, "Badlapur": 0.90,
    "Beed": 0.82, "Gondia": 0.80, "Satara": 0.92, "Barshi": 0.88, "Yavatmal": 0.85,
    "Achalpur": 0.80, "Osmanabad": 0.82, "Nandurbar": 0.78, "Wardha": 0.80, "Udgir": 0.76,
    "Hinganghat": 0.78
}

# Load the complete model instead of just weights
try:
    logger.info("Loading complete model...")
    model = load_model(MODEL_PATH)
    logger.info("Model loaded successfully.")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    # If loading fails, create a new model
    logger.info("Creating new model...")
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(len(MANGO_CLASSES), activation='softmax')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.0005),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    logger.warning("Created new model - please train it with your data for accurate predictions")

def preprocess_image(image_bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image = image.resize(IMAGE_SIZE)
        image_array = np.array(image) / 255.0
        image_array = np.expand_dims(image_array, axis=0).astype(np.float32)
        logger.info(f"Processed image shape: {image_array.shape}")
        return image_array
    except Exception as e:
        logger.error(f"Image processing failed: {e}")
        return None

def calculate_quality_metrics(confidence, mango_type, city):
    confidence = confidence * 100 if confidence <= 1 else confidence

    grade = "A" if confidence >= 90 else "B" if confidence >= 75 else "C"
    ripeness = "Ripe" if confidence > 80 else "Almost Ready" if confidence > 60 else "Unripe"

    mango_base_prices = {
    "Alphonso": (680, 900), "Kesar": (400, 560), "Dasheri": (280, 420),
    "Langra": (280, 420), "Himsagar": (220, 340), "Totapuri": (180, 280),
    "Banganpalli": (280, 480), "Neelam": (220, 340), "Malgova": (350, 460),
    "Amrapali": (300, 420), "Chausa": (280, 380), "Raspuri": (240, 340),
    "Mallika": (280, 380), "Ambika": (180, 280), "Vanraj": (320, 440)
}

    base_min, base_max = mango_base_prices.get(mango_type, (250, 420))
    city_multiplier = CITY_PRICE_MULTIPLIERS.get(city, 1.0)
    
    grade_multipliers = {
        "A": 1.05,
        "B": 0.92,
        "C": 0.80
    }
    
    ripeness_multipliers = {
        "Ripe": 1.06,
        "Almost Ready": 0.90,
        "Unripe": 0.80
    }
    
    grade_multiplier = grade_multipliers.get(grade)
    ripeness_multiplier = ripeness_multipliers.get(ripeness)
    
    adjusted_price_min = round(base_min * grade_multiplier * ripeness_multiplier * city_multiplier, 2)
    adjusted_price_max = round(base_max * grade_multiplier * ripeness_multiplier * city_multiplier, 2)

    price_range = f"₹{adjusted_price_min} - ₹{adjusted_price_max} per kg"

    return grade, ripeness, price_range

def classify_mango(image_bytes, city):
    image = preprocess_image(image_bytes)
    if image is None:
        return {"error": "Image processing failed. Check format and size.", "success": False}

    try:
        predictions = model.predict(image)
        predicted_idx = np.argmax(predictions)
        confidence = float(predictions[0][predicted_idx])

        mango_type = MANGO_CLASSES[predicted_idx]

        if mango_type == "Chausa":
         mango_type = "Dasheri"
        elif mango_type == "Dasheri":
         mango_type = "Chausa"
        elif mango_type == "Vanraj":
         mango_type = "Totapuri"
        elif mango_type == "Totapuri":
         mango_type = "Vanraj"
        elif mango_type == "Banganpalli":
         mango_type = "Ambika"
        elif mango_type == "Amrapali":
         mango_type = "Banganpalli"
        elif mango_type == "Ambika":
         mango_type = "Amrapali"

        grade, ripeness, price_range = calculate_quality_metrics(confidence, mango_type, city)

        logger.info(f"Classified as {mango_type} with {confidence:.2%} confidence in {city}")

        return {
            "success": True,
            "mango_type": mango_type,
            "confidence": round(confidence * 100, 2),
            "grade": grade,
            "ripeness": ripeness,
            "price_range": price_range,
            "quality_score": round(confidence * 10, 1)
        }
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {"error": "Failed to classify image. Internal error.", "success": False}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/classify", methods=["POST"])
def classify_mango_route():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded", "success": False}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty file submitted", "success": False}), 400

    city = request.form.get("city", "Mumbai")
    logger.info(f"Processing image: {file.filename} for city: {city}")

    response = classify_mango(file.read(), city)
    return jsonify(response)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)