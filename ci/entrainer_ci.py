"""Entrainement rapide utilise par la CI (GitHub Actions et Jenkins).

Entraine le modele retenu (Random Forest), verifie qu'il est assez bon,
puis l'exporte dans api/model/model.joblib pour l'API et l'image Docker.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
       "adults", "children", "previous_cancellations", "adr",
       "total_of_special_requests"]
CAT = ["hotel", "market_segment", "deposit_type", "customer_type"]
F1_MINIMUM = 0.55  # en dessous, la CI echoue : on ne publie pas un mauvais modele

# 1. Donnees
df = pd.read_csv("data/hotel_bookings.csv").drop_duplicates()
df["children"] = df["children"].fillna(0)
df = df[(df["adr"] >= 0) & (df["adr"] < 5000) & (df["adults"] > 0)]
X, y = df[NUM + CAT], df["is_canceled"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 2. Modele retenu (meilleur F1 dans MLflow)
prep = ColumnTransformer([
    ("num", StandardScaler(), NUM),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
modele = RandomForestClassifier(n_estimators=100, max_depth=15,
                                class_weight="balanced", n_jobs=-1, random_state=42)
pipe = Pipeline([("prep", prep), ("modele", modele)]).fit(X_train, y_train)

# 3. Evaluation
pred, proba = pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1]
metriques = {
    "f1": round(f1_score(y_test, pred), 4),
    "recall": round(recall_score(y_test, pred), 4),
    "roc_auc": round(roc_auc_score(y_test, proba), 4),
}
print("Metriques :", metriques)

# 4. Export pour l'API + metriques pour les tests
Path("api/model").mkdir(parents=True, exist_ok=True)
joblib.dump(pipe, "api/model/model.joblib", compress=3)
Path("ci/metrics.json").write_text(json.dumps(metriques, indent=2))
print("Modele exporte dans api/model/model.joblib")

if metriques["f1"] < F1_MINIMUM:
    raise SystemExit(f"F1 trop faible ({metriques['f1']} < {F1_MINIMUM})")