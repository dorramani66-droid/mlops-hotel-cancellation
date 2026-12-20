# mlops-hotel-cancellation
# Prédiction de l'annulation des réservations d'hôtel

Projet MLOps, École Polytechnique de Sousse, 2026-2027
Binôme : Dorra Mani et Rania Dabbek

## Objectif
Prédire si une réservation d'hôtel sera annulée (classification binaire).

## Données
Hotel Booking Demand (Kaggle), cible : is_canceled

## Environnement virtuel

Dans PowerShell :

```powershell
.\venv\Scripts\Activate.ps1
```

Dans Git Bash :

```bash
source venv/Scripts/activate
```

## Entraîner et suivre les modèles avec MLflow

Installez les dépendances dans l'environnement virtuel :

```powershell
python -m pip install -r requirements-dev.txt
```

Lancez les expériences (régression logistique, Random Forest et Gradient
Boosting) depuis la racine du projet :

```powershell
python training/train_mlflow.py
```

Les métriques et modèles sont enregistrés dans MLflow. Le Random Forest est
enregistré sous l'alias `champion` et exporté vers
`models/hotel_cancellation_random_forest.joblib`.

Pour consulter les expériences dans l'interface MLflow, lancez dans un autre
terminal :

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Puis ouvrez http://127.0.0.1:5000.
 
 
