"""API de prediction des annulations de reservations d'hotel."""
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

CHEMIN_MODELE = Path(__file__).parent / "model" / "model.joblib"
modele = joblib.load(CHEMIN_MODELE)

app = FastAPI(title="Hotel Cancellation API", version="1.0")


class Reservation(BaseModel):
    """Les informations d'une reservation (validation des entrees)."""
    hotel: Literal["City Hotel", "Resort Hotel"]
    lead_time: int = Field(ge=0, le=800, description="Jours entre reservation et arrivee")
    stays_in_weekend_nights: int = Field(ge=0, le=30)
    stays_in_week_nights: int = Field(ge=0, le=60)
    adults: int = Field(ge=1, le=10)
    children: int = Field(ge=0, le=10)
    previous_cancellations: int = Field(ge=0, le=30)
    adr: float = Field(ge=0, le=5000, description="Prix moyen par nuit")
    total_of_special_requests: int = Field(ge=0, le=5)
    market_segment: str = Field(examples=["Online TA"])
    deposit_type: Literal["No Deposit", "Non Refund", "Refundable"]
    customer_type: Literal["Transient", "Contract", "Transient-Party", "Group"]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": modele is not None}


@app.post("/predict")
def predict(reservation: Reservation):
    donnees = pd.DataFrame([reservation.model_dump()])
    proba = float(modele.predict_proba(donnees)[0, 1])
    return {
        "annulation": int(proba >= 0.5),
        "probabilite_annulation": round(proba, 3),
    }