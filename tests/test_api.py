from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)

RESERVATION = {
    "hotel": "City Hotel",
    "lead_time": 120,
    "stays_in_weekend_nights": 1,
    "stays_in_week_nights": 3,
    "adults": 2,
    "children": 0,
    "previous_cancellations": 0,
    "adr": 95.5,
    "total_of_special_requests": 1,
    "market_segment": "Online TA",
    "deposit_type": "No Deposit",
    "customer_type": "Transient",
}


def test_health():
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json()["status"] == "ok"


def test_predict_valide():
    reponse = client.post("/predict", json=RESERVATION)
    assert reponse.status_code == 200
    resultat = reponse.json()
    assert resultat["annulation"] in (0, 1)
    assert 0 <= resultat["probabilite_annulation"] <= 1


def test_predict_lead_time_negatif():
    reponse = client.post("/predict", json={**RESERVATION, "lead_time": -5})
    assert reponse.status_code == 422


def test_predict_hotel_inconnu():
    reponse = client.post("/predict", json={**RESERVATION, "hotel": "Hotel X"})
    assert reponse.status_code == 422


def test_predict_champ_manquant():
    incomplet = {k: v for k, v in RESERVATION.items() if k != "adr"}
    reponse = client.post("/predict", json=incomplet)
    assert reponse.status_code == 422



def test_predict_sans_adulte():
    reponse = client.post("/predict", json={**RESERVATION, "adults": 0})
    assert reponse.status_code == 422
    