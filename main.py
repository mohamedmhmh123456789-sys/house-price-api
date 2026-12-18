"""House Price Classification API (FastAPI).

Loads the pipeline trained by train_model.py and exposes:
  GET  /health   -> {"status": "ok"}
  GET  /meta     -> categories, class labels, price cut-offs, model info
  POST /predict  -> predicted class + probabilities (never an exact price)
"""
import math
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import preprocessing  # noqa: F401  (needed so joblib can unpickle the custom transformers)

MODEL_PATH = Path(__file__).with_name("house_price_model.joblib")
bundle = joblib.load(MODEL_PATH)
pipeline, meta = bundle["pipeline"], bundle["metadata"]
cats = meta["categories"]

app = FastAPI(title="House Price Classification API")

# Comma-separated list of allowed origins, e.g. "https://my-app.vercel.app". Default: any origin.
origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


class HouseInput(BaseModel):
    Area_Sqft: float
    Bedrooms: int
    Bathrooms: int
    Age_Years: float
    Location: str
    Furnishing_Status: str
    Property_Type: str
    Parking_Spaces: int
    Garden_Available: int
    Distance_To_City_Center_Km: float


def problems(h: HouseInput) -> list[dict]:
    """Friendly, machine-readable validation errors (the frontend translates the codes)."""
    errs = []
    for field in ["Area_Sqft", "Age_Years", "Distance_To_City_Center_Km"]:
        if not math.isfinite(getattr(h, field)):
            errs.append({"code": "not_a_number", "field": field})
    if errs:
        return errs
    if h.Area_Sqft <= 0:
        errs.append({"code": "positive", "field": "Area_Sqft"})
    if h.Bedrooms < 1:
        errs.append({"code": "at_least_one", "field": "Bedrooms"})
    if h.Bathrooms < 1:
        errs.append({"code": "at_least_one", "field": "Bathrooms"})
    if h.Age_Years < 0:
        errs.append({"code": "negative", "field": "Age_Years"})
    if h.Parking_Spaces < 0:
        errs.append({"code": "negative", "field": "Parking_Spaces"})
    if h.Distance_To_City_Center_Km < 0:
        errs.append({"code": "negative", "field": "Distance_To_City_Center_Km"})
    if h.Garden_Available not in (0, 1):
        errs.append({"code": "invalid_choice", "field": "Garden_Available"})
    for field in ["Location", "Furnishing_Status", "Property_Type"]:
        if getattr(h, field) not in cats[field]:
            errs.append({"code": "invalid_choice", "field": field})
    return errs


def warnings_for(h: HouseInput) -> list[dict]:
    out = []
    for field, (lo, hi) in meta["typical_range"].items():
        v = getattr(h, field)
        if v < lo or v > hi:
            out.append({"code": "outside_typical", "field": field, "low": lo, "high": hi})
    for field, (lo, hi) in meta["observed_range"].items():
        v = getattr(h, field)
        if v < lo or v > hi:
            out.append({"code": "extrapolation", "field": field, "low": lo, "high": hi})
    return out


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errs = [{"code": "invalid_value", "field": str(e["loc"][-1])} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"errors": errs})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/meta")
def get_meta():
    return {
        "categories": cats,
        "class_labels": {str(k): v for k, v in meta["class_labels"].items()},
        "price_cutoffs": meta["price_cutoffs"],
        "defaults": meta["defaults"],
        "model_name": meta["model_name"],
        "test_accuracy": meta["test_accuracy"],
        "rf_test_accuracy": meta.get("random_forest_test_accuracy"),
        "per_class": meta.get("per_class"),
        "confusion_matrix": meta.get("confusion_matrix"),
        "n_train": meta["n_train"],
        "n_test": meta["n_test"],
    }


@app.post("/predict")
def predict(h: HouseInput):
    errs = problems(h)
    if errs:
        return JSONResponse(status_code=422, content={"errors": errs})
    try:
        frame = pd.DataFrame([h.model_dump()])[meta["feature_columns"]]  # same order as training
        class_id = int(pipeline.predict(frame)[0])
        probs = {}
        if hasattr(pipeline, "predict_proba"):
            probs = {
                meta["class_labels"][int(c)]: float(p)
                for c, p in zip(pipeline.classes_, pipeline.predict_proba(frame)[0])
            }
    except Exception:
        return JSONResponse(status_code=500, content={"errors": [{"code": "prediction_failed", "field": ""}]})
    return {
        "class_id": class_id,
        "label": meta["class_labels"][class_id],
        "probabilities": probs,
        "warnings": warnings_for(h),
    }
