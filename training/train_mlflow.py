import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
       "adults", "children", "previous_cancellations", "adr",
       "total_of_special_requests"]
CAT = ["hotel", "market_segment", "deposit_type", "customer_type"]

# MLflow enregistre tout dans le fichier mlflow.db
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("hotel-cancellation")

# 1. Charger et nettoyer
df = pd.read_csv("data/hotel_bookings.csv").drop_duplicates()
df["children"] = df["children"].fillna(0)
df = df[(df["adr"] >= 0) & (df["adr"] < 5000) & (df["adults"] > 0)]

X, y = df[NUM + CAT], df["is_canceled"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 2. Les essais a comparer
essais = {
    "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "random_forest": RandomForestClassifier(n_estimators=100, max_depth=15,
                                            class_weight="balanced", n_jobs=-1, random_state=42),
    "gradient_boosting": GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42),
}

# 3. Un run MLflow par essai
for nom, modele in essais.items():
    with mlflow.start_run(run_name=nom):
        prep = ColumnTransformer([
            ("num", StandardScaler(), NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
        pipe = Pipeline([("prep", prep), ("modele", modele)]).fit(X_train, y_train)
        pred, proba = pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1]

        mlflow.log_param("modele", nom)
        mlflow.log_params(modele.get_params())
        metriques = {
            "f1": f1_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
            "accuracy": accuracy_score(y_test, pred),
        }
        mlflow.log_metrics(metriques)
        mlflow.sklearn.log_model(pipe, name="model", input_example=X_test.head(3),
                                 serialization_format="cloudpickle")
        print(f"{nom} : " + " ".join(f"{k}={v:.3f}" for k, v in metriques.items()))