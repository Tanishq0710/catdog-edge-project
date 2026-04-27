from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="../model/model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Validate file
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded ❌"})

        file = request.files["file"]

        if file.filename == "":
            return jsonify({"error": "Empty file ❌"})

        # Preprocess image
        img = Image.open(file).convert("RGB").resize((128,128))
        img = np.array(img) / 255.0
        img = np.expand_dims(img, axis=0).astype(np.float32)

        # Inference
        interpreter.set_tensor(input_details[0]['index'], img)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])

        prediction = float(output[0][0])

        # Clean structured response
        if prediction > 0.5:
            label = "Dog 🐶"
            confidence = prediction * 100
        else:
            label = "Cat 🐱"
            confidence = (1 - prediction) * 100

        return jsonify({
            "label": label,
            "confidence": round(confidence, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)