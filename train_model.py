import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score

ROOT = Path(__file__).resolve().parent

def feature_builder(req):
    return {
        "format": req.format,
        "team1": req.team1,
        "team2": req.team2,
        "toss_winner": req.toss_winner or "Unknown",
        "venue": req.venue or "Unknown",
        "innings1_wickets": req.wickets_lost
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/matches.csv")
    args = parser.parse_args()
    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path
    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = ["format", "team1", "team2", "toss_winner", "venue",
                "innings1_runs", "innings1_wickets", "team1_won"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit("Missing required columns: " + ", ".join(missing))
    df = df.dropna(subset=["format", "team1", "team2", "innings1_runs", "team1_won"])
    df["format"] = df["format"].astype(str).str.upper()
    df = df[df["format"].isin(["T20", "ODI", "TEST"])]
    if len(df) < 100:
        raise SystemExit("At least 100 valid rows required for this starter trainer; thousands are recommended.")
    cats = ["format", "team1", "team2", "toss_winner", "venue"]
    nums = ["innings1_wickets"]
    X = df[cats + nums]
    y_score = df["innings1_runs"].astype(float)
    y_win = df["team1_won"].astype(int)

    prep = ColumnTransformer([
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cats),
        ("num", SimpleImputer(strategy="median"), nums)
    ])
    score_model = Pipeline([("prep", prep), ("model", RandomForestRegressor(
        n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1))])
    winner_model = Pipeline([("prep", prep), ("model", RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced",
        random_state=42, n_jobs=-1))])

    X_train, X_test, ys_train, ys_test = train_test_split(X, y_score, test_size=0.2, random_state=42)
    _, _, yw_train, yw_test = train_test_split(X, y_win, test_size=0.2, random_state=42)
    score_model.fit(X_train, ys_train)
    winner_model.fit(X_train, yw_train)
    print("Score MAE:", round(mean_absolute_error(ys_test, score_model.predict(X_test)), 2))
    print("Winner accuracy:", round(accuracy_score(yw_test, winner_model.predict(X_test)), 3))

    joblib.dump({"score_model": score_model, "winner_model": winner_model,
                 "feature_builder": feature_builder}, ROOT / "model.joblib")
    print("Saved:", ROOT / "model.joblib")

if __name__ == "__main__":
    main()
