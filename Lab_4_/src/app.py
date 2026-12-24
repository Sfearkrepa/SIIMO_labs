import hashlib
import os
from pathlib import Path
from typing import Annotated

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from src.common import FEATURES, frame, read_json

directory = Path(os.environ.get("MODEL_DIR", "exports/v2"))
metadata = read_json(directory / "metadata.json")
filename = directory / "pipeline.joblib"
if hashlib.sha256(filename.read_bytes()).hexdigest() != metadata["sha256"]:
    raise RuntimeError("Exported pipeline failed the SHA-256 check")
pipeline = joblib.load(filename)
if list(pipeline.feature_names_in_) != FEATURES or metadata["features"] != FEATURES:
    raise RuntimeError("Features in the export do not match the API schema")

app = FastAPI(title="Customer Personality Segmentation API", version="1.0")


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    income: Annotated[float, Field(ge=0, le=10_000_000, allow_inf_nan=False)] | None
    product_spend: Annotated[float, Field(ge=0, le=10_000_000, allow_inf_nan=False)]
    recency_days: Annotated[int, Field(ge=0, le=3650)]
    purchase_count: Annotated[int, Field(ge=0, le=10000)]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    customers: Annotated[list[Customer], Field(min_length=1, max_length=100)]


@app.get("/health")
def health():
    return {"status": "ok", "model_version": metadata["version"], "k": metadata["k"]}


@app.get("/model")
def model():
    return metadata


@app.post("/predict")
def predict(request: Request):
    vectors = frame([customer.model_dump() for customer in request.customers])
    return {"model_version": metadata["version"], "clusters": pipeline.predict(vectors).tolist()}
