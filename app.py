
import os
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load TF-IDF vectorizer
vectorizer_path = os.path.join(BASE_DIR, "tfidf_vectorizer.pkl")
tfidf = joblib.load(vectorizer_path)

# Load all three trained models
models = {
    "svm": {
        "model": joblib.load(os.path.join(BASE_DIR, "linear_svm.pkl")),
        "name": "Linear SVM"
    },
    "logistic": {
        "model": joblib.load(os.path.join(BASE_DIR, "logistic_regression.pkl")),
        "name": "Logistic Regression"
    },
    "naive_bayes": {
        "model": joblib.load(os.path.join(BASE_DIR, "naive_bayes.pkl")),
        "name": "Multinomial Naive Bayes"
    }
}

app = Flask(__name__)
CORS(app)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Fake News Detection API is running",
        "status": "success",
        "available_models": [
            model["name"] for model in models.values()
        ]
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "Send a JSON object"}), 400

    title = str(data.get("title") or "").strip()
    text = str(data.get("text") or "").strip()

    if not title and not text:
        return jsonify({
            "error": "Enter a news title or article text"
        }), 400

    # Select model (default: Linear SVM)
    selected_model = str(data.get("model") or "svm").strip().lower()

    if selected_model not in models:
        return jsonify({
            "error": "Invalid model selected",
            "available_models": list(models.keys())
        }), 400

    try:
        news = (title + " " + text).strip()
        news_vector = tfidf.transform([news])

        model_info = models[selected_model]
        prediction = int(model_info["model"].predict(news_vector)[0])

    except Exception as e:
        return jsonify({
            "error": "Prediction failed",
            "details": str(e)
        }), 500

    return jsonify({
        "prediction": "FAKE" if prediction == 0 else "REAL",
        "label": prediction,
        "model": model_info["name"],
        "model_key": selected_model,
        "warning": (
            "This is a model prediction, not verified fact-checking."
        )
    })


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
