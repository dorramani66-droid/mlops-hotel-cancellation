"""Charge le modele 'champion' du registry et l'exporte dans api/model/."""
from pathlib import Path

import joblib
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")

modele = mlflow.sklearn.load_model("models:/hotel-cancellation-model@champion")

Path("api/model").mkdir(parents=True, exist_ok=True)
joblib.dump(modele, "api/model/model.joblib", compress=3)
print("Modele exporte dans api/model/model.joblib")