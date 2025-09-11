import os
import subprocess
from flask import Flask, render_template, request
import joblib, json, pandas as pd
from pathlib import Path
os.environ["KAGGLE_CONFIG_DIR"] = str(Path.home() / ".kaggle")

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)

CSV_FILE = DATA_DIR / "creditcard.csv"

# if not CSV_FILE.exists():
#     print("Downloading dataset from Kaggle...")
#     subprocess.run([
#         "kaggle", "datasets", "download",
#         "-d", "data/creditcard.csv", 
#         "-p", str(DATA_DIR),
#         "--unzip"
#     ])
# else:
#     print("Dataset already exists, skipping download.")

BASE_DIR = Path(__file__).resolve().parent 
MODELS_DIR = BASE_DIR / "models"
TEMPLATE_DIR = BASE_DIR / "templates"

app = Flask(__name__, template_folder=TEMPLATE_DIR)

pipeline = joblib.load(MODELS_DIR / "fraud_pipeline.joblib")
feature_names = json.loads((MODELS_DIR / "feature_names.json").read_text())

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    proba = None
    if request.method == "POST":
        values = [float(request.form.get(f) or 0) for f in feature_names]
        X = pd.DataFrame([values], columns=feature_names)
        proba = float(pipeline.predict_proba(X)[:,1][0])
        prediction = int(proba >= 0.5)
    return render_template("index.html", feature_names=feature_names,
                           prediction=prediction, proba=proba)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
