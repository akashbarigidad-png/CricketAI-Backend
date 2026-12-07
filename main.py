from pathlib import Path
from typing import Optional
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "model.joblib"

app = FastAPI(title="Cricket AI Prediction Pro API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict to your app/domain in production.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictionRequest(BaseModel):
    format: str = Field(pattern="^(T20|ODI|TEST)$")
    team1: str = Field(min_length=2, max_length=60)
    team2: str = Field(min_length=2, max_length=60)
    venue: str = "Unknown"
    toss_winner: Optional[str] = None
    batting_first: Optional[str] = None
    innings1_runs_so_far: Optional[int] = Field(default=None, ge=0, le=1000)
    overs_completed: Optional[float] = Field(default=None, ge=0, le=150)
    wickets_lost: int = Field(default=0, ge=0, le=10)

def load_model():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            return None
    return None

@app.get("/")
def root():
    return {"name": "Cricket AI Prediction Pro", "version": "1.0.0"}

@app.get("/health")
def health():
    model = load_model()
    return {
        "status": "ok",
        "model_status": "TRAINED" if model else "NOT_TRAINED",
        "message": "Backend reachable. Live cricket feed requires a configured licensed data provider."
    }

@app.post("/predict")
def predict(req: PredictionRequest):
    if req.team1.strip().lower() == req.team2.strip().lower():
        raise HTTPException(400, "Please select two different teams.")

    model = load_model()
    trained = model is not None
    fmt = req.format
    max_overs = {"T20": 20, "ODI": 50, "TEST": 90}[fmt]
    innings_limit = {"T20": 200, "ODI": 500, "TEST": 700}[fmt]

    # A simple transparent baseline is used only when no trained model exists.
    # It is explicitly labelled DEMO and must not be treated as a real forecast.
    if trained:
        features = model["feature_builder"](req)
        score = float(model["score_model"].predict([features])[0])
        win_p = float(model["winner_model"].predict_proba([features])[0][1])
        source = "TRAINED_HISTORICAL_MODEL"
    else:
        # Clearly marked fallback; not a trained AI prediction.
        base = {"T20": 158, "ODI": 268, "TEST": 330}[fmt]
        toss_adjust = 4 if req.toss_winner else 0
        score = float(base + toss_adjust)
        win_p = 0.50
        source = "DEMO_NOT_TRAINED"

    score = max(30.0, min(score, innings_limit))
    milestones = [6, 10, 12, 15] if fmt == "T20" else ([10, 20, 30, 40] if fmt == "ODI" else [15, 30, 60, 90])
    projections = {}
    for over in milestones:
        fraction = min(over / max_overs, 1.0)
        # Simple proportional projection; trained total score estimate anchors output.
        projections[str(over)] = round(score * fraction * (1.04 if over < max_overs * 0.4 else 1.0))

    winner = req.team1 if win_p >= 0.5 else req.team2
    return {
        "status": "ok",
        "source": source,
        "warning": None if trained else "DEMO ONLY: upload real historical match data and train the model before relying on predictions.",
        "format": fmt,
        "teams": [req.team1, req.team2],
        "toss_prediction": {"team1_probability": 50, "team2_probability": 50, "note": "Toss is random; no reliable toss prediction."},
        "winner_prediction": {
            "team": winner,
            "team1_probability": round(win_p * 100, 1),
            "team2_probability": round((1 - win_p) * 100, 1)
        },
        "first_innings_runs_estimate": round(score),
        "over_run_estimates": projections,
        "total_runs_estimate": round(score),
        "wickets_estimate": 6 if fmt == "T20" else (7 if fmt == "ODI" else 10),
        "model_status": "TRAINED" if trained else "NOT_TRAINED"
    }
