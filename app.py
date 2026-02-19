from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model("model/dogbreed.h5")

# Load real class names
import json
with open("model/class_names.json", "r") as f:
    class_names = json.load(f)


def predict_image(img_path):
    img = Image.open(img_path).convert("RGB").resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    return class_names[np.argmax(predictions)]

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]
        filepath = os.path.join("static/uploads", file.filename)
        file.save(filepath)

        result = predict_image(filepath)
        return render_template("result.html", prediction=result, image_path=filepath)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
