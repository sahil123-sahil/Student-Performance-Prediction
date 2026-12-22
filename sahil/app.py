"""
Flask Web Application for ML: Student Performance Prediction System.
Provides an interactive prediction dashboard, model evaluation metrics,
diagnostic plots, and live model retraining (including CSV upload).
"""

import os
import time
try:
    from flask import Flask, jsonify, render_template, request  # type: ignore[import-not-found]
except ImportError as exc:
    raise ImportError("Flask is required. Install it with 'python -m pip install flask'") from exc

from predict import StudentPredictor
from train import train_pipeline


app = Flask(__name__)

DATA_PATH = os.path.join("data", "student_performance.csv")
MODEL_PATH = os.path.join("models", "student_model.json")
PLOTS_DIR = os.path.join("static", "plots")

# Ensure a trained model exists on startup
if not os.path.exists(MODEL_PATH):
    train_pipeline(data_path=DATA_PATH, model_path=MODEL_PATH, plots_dir=PLOTS_DIR)

predictor = StudentPredictor(MODEL_PATH)


@app.route("/")
def index():
    return render_template(
        "index.html",
        bundle=predictor.bundle,
        cache_bust=int(time.time()),
    )


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify({
        "metadata": predictor.bundle["metadata"],
        "metrics": predictor.bundle["metrics"],
        "feature_importance": predictor.bundle["feature_importance"],
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    required = predictor.bundle["metadata"]["feature_columns"]
    try:
        features = {col: float(payload[col]) for col in required}
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid or missing feature input: {exc}"}), 400

    model_choice = payload.get("model_choice", "best")
    result = predictor.predict(features, model_choice=model_choice)
    return jsonify(result)


@app.route("/api/train", methods=["POST"])
def api_train():
    epochs = 120
    lr = 0.005
    data_path = DATA_PATH

    if request.content_type and "multipart/form-data" in request.content_type:
        epochs = int(request.form.get("epochs", 120))
        lr = float(request.form.get("lr", 0.005))
        uploaded = request.files.get("dataset")
        if uploaded and uploaded.filename:
            os.makedirs("data", exist_ok=True)
            custom_path = os.path.join("data", "uploaded_dataset.csv")
            uploaded.save(custom_path)
            data_path = custom_path
    else:
        payload = request.get_json(silent=True) or {}
        epochs = int(payload.get("epochs", 120))
        lr = float(payload.get("lr", 0.005))

    epochs = max(20, min(epochs, 500))
    lr = max(0.0005, min(lr, 0.05))

    try:
        bundle = train_pipeline(
            data_path=data_path,
            model_path=MODEL_PATH,
            plots_dir=PLOTS_DIR,
            epochs=epochs,
            lr=lr,
        )
        predictor.reload()
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({
        "message": "Models retrained successfully.",
        "metadata": bundle["metadata"],
        "metrics": bundle["metrics"],
        "feature_importance": bundle["feature_importance"],
        "cache_bust": int(time.time()),
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
