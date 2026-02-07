from flask import Flask, request, jsonify, render_template
import cv2
import numpy as np
import joblib
import os
from skimage.feature import local_binary_pattern

app = Flask(__name__)

# Load model and scaler (Flask 3.x compatible)
def load_model():
    global model, scaler
    model = joblib.load("diabetes_detection_model.pkl")
    scaler = joblib.load("scaler.pkl")

# Function to extract LBP features
def extract_lbp_features(image):
    radius = 1
    n_points = 8 * radius
    lbp = local_binary_pattern(image, n_points, radius, method='uniform')
    hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, n_points + 3),
        density=True
    )
    return hist

# Route to render the upload page
@app.route('/')
def home():
    return render_template('index.html')

# Route to handle image upload and prediction
@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No selected file"}), 400

        # Read uploaded image as grayscale
        image = cv2.imdecode(
            np.frombuffer(file.read(), np.uint8),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            return jsonify({"error": "Invalid image format"}), 400

        # Preprocess image
        image = cv2.GaussianBlur(image, (5, 5), 0)

        # Feature extraction
        features = extract_lbp_features(image)
        features = np.array(features).reshape(1, -1)

        # Normalize features
        features = scaler.transform(features)

        # Prediction
        prediction = model.predict(features)[0]

        suggestions = {
            "Diabetic": "Consult a doctor, monitor blood sugar levels, eat a healthy diet, and exercise regularly.",
            "Control": "Maintain a healthy lifestyle, eat balanced meals, and get regular health check-ups."
        }

        result = "Diabetic" if prediction == 1 else "Control"

        return jsonify({
            "prediction": result,
            "suggestions": suggestions[result]
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# App entry point
if __name__ == '__main__':
    load_model()        # Load model once at startup
    app.run(debug=True)

