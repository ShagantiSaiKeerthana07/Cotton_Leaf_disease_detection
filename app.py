
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)

# Load the trained CNN model
MODEL_PATH = os.path.join("model", "cotton_leaf_disease_model.keras")
model = tf.keras.models.load_model(MODEL_PATH)

# Class names in alphabetical order
class_names = [
    "bacterial_blight",
    "curl_virus",
    "fussarium_wilt",
    "healthy"
]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return "No file uploaded"

    file = request.files["file"]

    if file.filename == "":
        return "No file selected"

    try:
        image = Image.open(file).convert("RGB")
        image = image.resize((224, 224))

        image_array = np.array(image) / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        prediction = model.predict(image_array)

        predicted_index = np.argmax(prediction[0])
        predicted_class = class_names[predicted_index]
        confidence = float(prediction[0][predicted_index]) * 100

        return render_template(
            "index.html",
            prediction=predicted_class,
            confidence=round(confidence, 2)
        )

    except Exception as e:
        return f"Error processing image: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)
