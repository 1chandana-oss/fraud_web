from flask import Flask, render_template, request
import joblib, json, pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
TEMPLATE_DIR = BASE_DIR / "templates"

# Initialize Flask app
app = Flask(__name__, template_folder=str(TEMPLATE_DIR))

# Load trained pipeline and feature names
pipeline = joblib.load(MODELS_DIR / "fraud_pipeline.joblib")
feature_names = json.loads((MODELS_DIR / "feature_names.json").read_text())

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    proba = None

    if request.method == "POST":
        try:
            # Collect user inputs in feature order
            values = [float(request.form.get(f) or 0) for f in feature_names]

            # Wrap into dataframe
            X = pd.DataFrame([values], columns=feature_names)

            # Make prediction
            proba = float(pipeline.predict_proba(X)[:, 1][0])
            prediction = int(proba >= 0.5)

        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template(
        "index.html",
        feature_names=feature_names,
        prediction=prediction,
        proba=proba
    )

# Local run (Render/Heroku will use gunicorn)
if __name__ == "__main__":
    app.run(debug=True)
