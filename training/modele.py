import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
       "adults", "children", "previous_cancellations", "adr",
       "total_of_special_requests"]
CAT = ["hotel", "market_segment", "deposit_type", "customer_type"]

# 1. Charger et nettoyer
df = pd.read_csv("data/hotel_bookings.csv").drop_duplicates()
df["children"] = df["children"].fillna(0)
df = df[(df["adr"] >= 0) & (df["adr"] < 5000) & (df["adults"] > 0)]

# 2. Separer train / test
X, y = df[NUM + CAT], df["is_canceled"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 3. Comparer deux modeles
modeles = {
    "Regression logistique": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=15,
                                            class_weight="balanced", n_jobs=-1, random_state=42),
}
for nom, modele in modeles.items():
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    pipe = Pipeline([("prep", prep), ("modele", modele)]).fit(X_train, y_train)
    pred, proba = pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1]
    print(f"{nom} : F1={f1_score(y_test, pred):.3f} "
          f"recall={recall_score(y_test, pred):.3f} AUC={roc_auc_score(y_test, proba):.3f}")