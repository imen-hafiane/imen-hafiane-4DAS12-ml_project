"""Exporte le modèle champion du Registry MLflow dans model/ (pour l'image Docker)."""

import os
import shutil
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_NAME = "churn-prediction"
ALIAS = "champion"
OUTPUT_DIR = Path("model")


def export_champion():
    """Télécharge le modèle @champion et le sauvegarde avec son scaler."""
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    OUTPUT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, OUTPUT_DIR / "model.joblib")
    shutil.copy("scaler.joblib", OUTPUT_DIR / "scaler.joblib")
    print(f"Modèle {MODEL_NAME}@{ALIAS} exporté dans {OUTPUT_DIR}/")
    return model


if __name__ == "__main__":
    export_champion()
