# Prédiction de l'annulation des réservations d'hôtel — chaîne MLOps complète

Projet MLOps · École Polytechnique de Sousse · Classe ingénieur · 2026-2027
Enseignant : Bilel Amdouni
Binôme : **Dorra Mani** (`dorramani66-droid`) et **Rania Dabbek** (`RaniaDK`)

[![CI/CD](https://github.com/dorramani66-droid/mlops-hotel-cancellation/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/dorramani66-droid/mlops-hotel-cancellation/actions/workflows/ci.yml)

---

## 1. Le problème

Quand une réservation est annulée au dernier moment, la chambre reste vide et l'hôtel perd de l'argent.
Notre modèle prédit, au moment de la réservation, si elle risque d'être annulée.
L'hôtel peut alors relancer le client, demander un acompte ou ajuster sa surréservation.

- **Type** : classification binaire
- **Cible** : `is_canceled` (1 = annulée, 0 = maintenue)

## 2. Les données

- **Source** : [Hotel Booking Demand (Kaggle)](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand), environ 119 000 réservations de deux hôtels au Portugal (2015-2017).
- **Nettoyage** : doublons supprimés, `children` manquant remplacé par 0, prix aberrants et réservations sans adulte retirés.
- **Fuite de données évitée** : `reservation_status` et `reservation_status_date` sont exclues, car elles contiennent déjà la réponse.
- **Variables** : 8 numériques (délai avant l'arrivée, nuits, adultes, enfants, annulations passées, prix moyen, demandes spéciales) et 4 catégorielles (hôtel, segment de marché, type d'acompte, type de client).
- **Découpage** : 80 % entraînement, 20 % test, stratifié.

## 3. Les résultats

Trois essais suivis avec MLflow (détails dans [`docs/REFLEXION.md`](docs/REFLEXION.md)) :

| Modèle | F1 | Recall | ROC-AUC |
|---|---|---|---|
| Régression logistique | 0,557 | 0,711 | 0,762 |
| **Random Forest (retenu)** | **0,603** | **0,719** | **0,816** |
| Gradient Boosting | 0,549 | 0,458 | 0,802 |

Le Random Forest a le meilleur F1, le meilleur recall et la meilleure AUC.
Le recall est prioritaire, car rater une annulation coûte une chambre vide.
L'accuracy n'est pas utilisée seule : les classes sont déséquilibrées.

## 4. La chaîne MLOps

```mermaid
flowchart LR
    A[Données<br/>hotel_bookings.csv] --> B[Entraînement<br/>3 modèles]
    B --> C[MLflow<br/>suivi des runs]
    C --> D[Model Registry<br/>alias champion]
    D --> E[API FastAPI<br/>/health /predict]
    E --> F[Image Docker]
    G[git push] --> H[GitHub Actions<br/>et Jenkins]
    H -->|entraîne, teste, construit| F
    F -->|publication depuis develop| I[GHCR]
    I --> J[Docker Compose<br/>API + MLflow]
    I --> K[Kubernetes<br/>2 réplicas]
```

| Étape | Outil | Fichiers |
|---|---|---|
| Modèle | pandas, scikit-learn | `data/`, `training/modele.py` |
| Suivi des essais | MLflow | `training/train_mlflow.py`, `training/lire_runs.py` |
| Registry | MLflow Model Registry | `registry/enregistrer_modele.py`, `registry/exporter_modele.py` |
| API | FastAPI | `api/app.py` |
| Tests | pytest | `tests/test_api.py`, `tests/test_ci.py` |
| Conteneurs | Docker, Docker Compose | `docker/Dockerfile`, `docker/docker-compose.yml`, `.dockerignore` |
| CI/CD | GitHub Actions, GHCR, Jenkins | `.github/workflows/ci.yml`, `ci/entrainer_ci.py`, `Jenkinsfile` |
| Bonus | Kubernetes | `k8s/configmap.yaml`, `k8s/deployment.yaml`, `k8s/service.yaml` |

## 5. Arborescence

```
mlops-hotel-cancellation/
├── README.md
├── .gitignore
├── .dockerignore
├── requirements.txt          # dépendances de l'API
├── requirements-dev.txt      # entraînement et tests
├── pytest.ini
├── Jenkinsfile
├── .github/workflows/ci.yml
├── data/hotel_bookings.csv
├── training/                 # modele.py, train_mlflow.py, lire_runs.py
├── registry/                 # enregistrer_modele.py, exporter_modele.py
├── api/app.py
├── tests/                    # test_api.py, test_ci.py
├── ci/entrainer_ci.py
├── docker/                   # Dockerfile, docker-compose.yml
├── k8s/                      # configmap, deployment, service
└── docs/REFLEXION.md
```

Jamais dans Git : `venv/`, `.venv/`, `mlruns/`, `mlflow.db`, `api/model/*.joblib`, `__pycache__/` et tout fichier contenant un jeton ou un mot de passe.

## 6. Lancer le projet

### Installation

```bash
python -m venv venv
source venv/Scripts/activate        # Git Bash (Windows)
# venv\Scripts\activate             # PowerShell
python -m pip install -r requirements-dev.txt
```

### Entraînement et suivi MLflow

```bash
python training/train_mlflow.py
python training/lire_runs.py
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

### Registry et API

```bash
python registry/enregistrer_modele.py    # meilleur run -> alias "champion"
python registry/exporter_modele.py       # -> api/model/model.joblib
python -m uvicorn api.app:app --reload   # http://127.0.0.1:8000/docs
python -m pytest -v
```

Exemple de requête `POST /predict` :

```json
{
  "hotel": "City Hotel", "lead_time": 120,
  "stays_in_weekend_nights": 1, "stays_in_week_nights": 3,
  "adults": 2, "children": 0, "previous_cancellations": 0,
  "adr": 95.5, "total_of_special_requests": 1,
  "market_segment": "Online TA", "deposit_type": "No Deposit",
  "customer_type": "Transient"
}
```

Réponse : `{"annulation": 0, "probabilite_annulation": 0.217}`.
Une entrée invalide (par exemple `lead_time` négatif) renvoie une erreur 422.

### Docker : tout démarrer en une commande

```bash
docker compose -f docker/docker-compose.yml up --build -d
# API : http://localhost:8000/docs     MLflow : http://localhost:5000
docker compose -f docker/docker-compose.yml down
```

### Image publiée sur GHCR

```bash
docker pull ghcr.io/dorramani66-droid/hotel-cancellation-api:latest
docker run -d -p 8000:8000 ghcr.io/dorramani66-droid/hotel-cancellation-api:latest
```

### Kubernetes (bonus)

```bash
kubectl apply -f k8s/
kubectl get pods,svc                                # API : http://localhost:30080/docs
kubectl rollout restart deployment/hotel-api        # mise à jour sans coupure
kubectl rollout status deployment/hotel-api
```

## 7. Intégration et déploiement continus

À chaque `push` (branches `develop` et `projet-*`) :

1. **GitHub Actions** installe les dépendances, entraîne le modèle (`ci/entrainer_ci.py`), vérifie que le F1 dépasse 0,55, lance les tests et construit l'image.
2. L'image est testée : le conteneur doit répondre sur `/health`.
3. **Depuis `develop` uniquement**, l'image est publiée sur GHCR avec les tags `latest` et le SHA du commit.
4. **Jenkins** exécute la même chaîne grâce au `Jenkinsfile`, déclenchée par un webhook GitHub.

Les jetons ne sont jamais dans le dépôt : GitHub Actions utilise `GITHUB_TOKEN`, et Jenkins un identifiant stocké dans ses Credentials.

## 8. Organisation Git

- `develop` contient la dernière version ; chaque partie a sa branche, fusionnée par Pull Request.
- Branches : `projet-modele`, `projet-readme`, `projet-mlflow`, `projet-docs`, `projet-api`, `projet-docker`, `projet-cicd`, `projet-jenkins`, `projet-k8s`.
- Messages de commit : `Projet : …`.

## 9. Répartition du travail

| Partie | Dorra Mani | Rania Dabbek |
|---|---|---|
| Modèle et données | Préparation, premier modèle | Description du projet |
| MLflow | Suivi des 3 essais | Réflexion sur les essais (`REFLEXION.md`) |
| Registry et API | Registry, API, 5 tests | Dépendances, test supplémentaire |
| Docker | Dockerfile, `.dockerignore` | docker-compose (API + MLflow) |
| CI/CD | GitHub Actions, publication GHCR | Jenkinsfile, webhook |
| Kubernetes | ConfigMap, Deployment | Service, mise à jour sans coupure |