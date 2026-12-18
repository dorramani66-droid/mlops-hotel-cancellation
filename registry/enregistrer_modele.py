"""Enregistre le meilleur run (meilleur F1) dans le Model Registry de MLflow."""
import mlflow
from mlflow import MlflowClient

NOM_MODELE = "hotel-cancellation-model"

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

# 1. Trouver le meilleur run
runs = mlflow.search_runs(experiment_names=["hotel-cancellation"],
                          order_by=["metrics.f1 DESC"])
meilleur = runs.iloc[0]
run_id = meilleur["run_id"]
print(f"Meilleur run : {meilleur['tags.mlflow.runName']} (F1 = {meilleur['metrics.f1']:.3f})")

# 2. L'enregistrer dans le registry (cree une nouvelle version)
version = mlflow.register_model(f"runs:/{run_id}/model", NOM_MODELE)

# 3. Lui donner l'alias "champion"
client.set_registered_model_alias(NOM_MODELE, "champion", version.version)
print(f"Modele {NOM_MODELE} version {version.version} -> alias 'champion'")