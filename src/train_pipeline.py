import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.pipeline import Pipeline
import joblib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data/creditcard.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)
X = df.drop("Class", axis=1)
y = df["Class"]

feature_names = X.columns.tolist()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", BalancedRandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1))
])

# Train
pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:,1]
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))

# Save pipeline & feature names
joblib.dump(pipeline, MODELS_DIR / "fraud_pipeline.joblib")
with open(MODELS_DIR / "feature_names.json", "w") as f:
    json.dump(feature_names, f)
print("Pipeline and feature names saved!")
