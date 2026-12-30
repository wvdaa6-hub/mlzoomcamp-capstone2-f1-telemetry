"""FastAPI service: predict the F1 team from the telemetry of one lap.

Run locally:  uvicorn predict:app --host 0.0.0.0 --port 9696
Docs:         http://localhost:9696/docs
"""
from pathlib import Path
from typing import Annotated

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from telemetry import N_POINTS, clip_pedals, to_model_input

MODEL_DIR = Path(__file__).parent / "models"

# Load the model and the preprocessing saved by train.py (once, at startup)
prep = np.load(MODEL_DIR / "preprocessing.npz")
CIRCUITS = [str(c) for c in prep["circuits"]]
TEAMS = [str(t) for t in prep["teams"]]
CHANNELS = [str(c) for c in prep["channels"]]
PROFILES, CHANNEL_STD = prep["profiles"], prep["channel_std"]
session = ort.InferenceSession(str(MODEL_DIR / "model.onnx"), providers=["CPUExecutionProvider"])

# One channel of a lap: exactly N_POINTS values, measured at fixed distances along the lap
Channel = Annotated[list[float], Field(min_length=N_POINTS, max_length=N_POINTS)]


class Lap(BaseModel):
    """Telemetry of one lap, resampled to 100 points along the lap."""
    circuit: str = Field(examples=["Monza"], description="Circuit name, see GET /circuits")
    speed: Channel                                  # km/h
    throttle: Channel                               # 0-100 %
    brake: Channel                                  # 0-100
    n_gear: Channel                                 # 1-8
    rpm: Channel


app = FastAPI(title="F1 team from lap telemetry",
              description="Predicts which team drove a lap from its telemetry (1D-CNN, 2024 season).")


@app.get("/", include_in_schema=False)
def root():
    """Send visitors to the interactive docs."""
    return RedirectResponse("/docs")


@app.get("/circuits")
def circuits():
    """Circuits the model knows (the 24 races of 2024)."""
    return {"circuits": CIRCUITS}


@app.post("/predict")
def predict(lap: Lap):
    """Return the most likely team and the probability of every team."""
    if lap.circuit not in CIRCUITS:
        raise HTTPException(status_code=422, detail=f"Unknown circuit '{lap.circuit}', see GET /circuits")

    # Lap as array (1 lap, 100 points, 5 channels), then the same preprocessing as in training
    X = np.array([[getattr(lap, ch) for ch in CHANNELS]], dtype=np.float32).transpose(0, 2, 1)
    x = to_model_input(clip_pedals(X, CHANNELS), [CIRCUITS.index(lap.circuit)], PROFILES, CHANNEL_STD)

    # Model output (logits) -> probabilities with softmax
    logits = session.run(None, {"telemetry": x})[0][0]
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()

    order = np.argsort(probs)[::-1]                 # most likely team first
    return {
        "team": TEAMS[order[0]],
        "probability": round(float(probs[order[0]]), 3),
        "probabilities": {TEAMS[i]: round(float(probs[i]), 3) for i in order},
    }
