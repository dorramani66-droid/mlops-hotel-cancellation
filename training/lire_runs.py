import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Lire tous les runs, du meilleur F1 au moins bon
runs = mlflow.search_runs(experiment_names=["hotel-cancellation"],
                          order_by=["metrics.f1 DESC"])
colonnes = ["tags.mlflow.runName", "metrics.f1", "metrics.recall", "metrics.roc_auc"]
print(runs[colonnes].to_string(index=False))

meilleur = runs.iloc[0]
print(f"\nMeilleur modele : {meilleur['tags.mlflow.runName']} "
      f"(F1 = {meilleur['metrics.f1']:.3f}, run_id = {meilleur['run_id']})")