"""Tests lances par la CI apres l'entrainement (ci/entrainer_ci.py)."""
import json
from pathlib import Path

import joblib
import pandas as pd

MODELE = Path("api/model/model.joblib")
METRIQUES = Path("ci/metrics.json")


def test_modele_exporte():
    assert MODELE.exists(), "Lancer d'abord : python ci/entrainer_ci.py"


def test_qualite_du_modele():
    metriques = json.loads(METRIQUES.read_text())
    assert metriques["f1"] >= 0.55
    assert metriques["roc_auc"] >= 0.75


def test_le_modele_predit_une_probabilite():
    modele = joblib.load(MODELE)
    reservation = pd.DataFrame([{
        "hotel": "Resort Hotel", "lead_time": 30,
        "stays_in_weekend_nights": 2, "stays_in_week_nights": 5,
        "adults": 2, "children": 1, "previous_cancellations": 0,
        "adr": 120.0, "total_of_special_requests": 2,
        "market_segment": "Direct", "deposit_type": "No Deposit",
        "customer_type": "Transient",
    }])
    proba = modele.predict_proba(reservation)[0, 1]
    assert 0 <= proba <= 1