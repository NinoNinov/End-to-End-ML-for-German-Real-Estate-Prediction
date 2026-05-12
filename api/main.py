from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import BaseRentFeatures, LiftFeatures

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    lift_path = ARTIFACT_DIR / "lift_classifier.joblib"
    baserent_path = ARTIFACT_DIR / "baserent_regressor.joblib"
    lift_meta_path = ARTIFACT_DIR / "lift_metadata.json"
    baserent_meta_path = ARTIFACT_DIR / "baserent_metadata.json"
    for p in (lift_path, baserent_path, lift_meta_path, baserent_meta_path):
        if not p.exists():
            raise RuntimeError(f"Missing artifact: {p}")
    app.state.lift_pipe = joblib.load(lift_path)
    app.state.baserent_pipe = joblib.load(baserent_path)
    app.state.lift_meta = json.loads(lift_meta_path.read_text(encoding="utf-8"))
    app.state.baserent_meta = json.loads(baserent_meta_path.read_text(encoding="utf-8"))
    yield


app = FastAPI(title="Germany Real Estate ML", lifespan=lifespan)


@app.get("/metadata")
def get_metadata():
    return JSONResponse(
        {"lift": app.state.lift_meta, "baserent": app.state.baserent_meta}
    )


@app.post("/predict_lift")
def predict_lift(payload: LiftFeatures):
    df = pd.DataFrame([payload.model_dump()])
    try:
        proba = app.state.lift_pipe.predict_proba(df)[0]
        pred = int(app.state.lift_pipe.predict(df)[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")
    return {
        "prediction": pred,
        "probability_no_lift": float(proba[0]),
        "probability_lift": float(proba[1]),
    }


@app.post("/predict_baserent")
def predict_baserent(payload: BaseRentFeatures):
    df = pd.DataFrame([payload.model_dump()])
    try:
        pred = float(app.state.baserent_pipe.predict(df)[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")
    return {"predicted_base_rent_eur": round(pred, 2)}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def root():
    return FileResponse(STATIC_DIR / "index.html")
