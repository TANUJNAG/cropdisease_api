from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = Flask(__name__)
CORS(app)

# ✅ Dummy MobileNetV2-based model
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2

input_tensor = Input(shape=(224, 224, 3))
base_model = MobileNetV2(include_top=False, input_tensor=input_tensor, weights=None)
x = GlobalAveragePooling2D()(base_model.output)
output_tensor = Dense(3, activation='softmax')(x)

model = Model(inputs=input_tensor, outputs=output_tensor)

# ✅ Preprocessing function
def preprocess(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
    array = np.array(image) / 255.0
    return np.expand_dims(array, axis=0)

# ✅ Prediction endpoint
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image_bytes = request.files["image"].read()
    input_tensor = preprocess(image_bytes)
    prediction = model.predict(input_tensor)[0]
    class_index = int(np.argmax(prediction))
    confidence = float(np.max(prediction))

    # Dummy label mapping — update when using real model
    labels = ["Potato___Late Blight", "Tomato___Leaf Mold", "Rice___Brown Spot"]
    label = labels[class_index] if class_index < len(labels) else "Unknown"
    crop, disease = label.split("___")
    treatment = f"Recommended treatment for {disease} in {crop}."

    return jsonify({
        "crop_type": crop,
        "disease_detected": disease,
        "confidence": round(confidence, 3),
        "treatment": treatment
    })

# ✅ Run the server
import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)