"""FastAPI service exposing the sentiment model.

Config via environment variables:
  MODEL_KIND  baseline | transformer   (default: baseline)
  MODEL_DIR   path to the saved model  (default: artifacts/<MODEL_KIND>)
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from . import __version__
from .predict import load_model, predict

log = logging.getLogger("ksent.api")
MAX_TEXT_CHARS = 1000
MAX_BATCH = 64


class PredictRequest(BaseModel):
    text: str = Field(..., examples=["이 영화 정말 재밌어요!"])

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be empty")
        if len(v) > MAX_TEXT_CHARS:
            raise ValueError(f"text longer than {MAX_TEXT_CHARS} characters")
        return v


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH)

    @field_validator("texts")
    @classmethod
    def each_valid(cls, v):
        for t in v:
            PredictRequest(text=t)
        return v


class Prediction(BaseModel):
    text: str
    label: str
    positive_probability: float
    confidence: float


class BatchResponse(BaseModel):
    model: str
    latency_ms: float
    predictions: list[Prediction]


def create_app(model=None) -> FastAPI:
    """App factory. Passing `model` lets tests inject a fake model."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.model is None:
            kind = os.getenv("MODEL_KIND", "baseline")
            path = os.getenv("MODEL_DIR", f"artifacts/{kind}")
            app.state.model = load_model(kind, path)
            log.info("loaded %s model from %s", kind, path)
        yield

    app = FastAPI(title="Korean Sentiment API", version=__version__, lifespan=lifespan)
    app.state.model = model

    @app.get("/health")
    def health():
        return {"status": "ok", "model": getattr(app.state.model, "name", None)}

    @app.post("/predict", response_model=Prediction)
    def predict_one(req: PredictRequest):
        try:
            return predict(app.state.model, [req.text])[0]
        except Exception as e:  # model failure should be a clean 500, not a stack trace
            log.exception("prediction failed")
            raise HTTPException(status_code=500, detail="prediction failed") from e

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(req: BatchRequest):
        t0 = time.perf_counter()
        try:
            preds = predict(app.state.model, req.texts)
        except Exception as e:
            log.exception("batch prediction failed")
            raise HTTPException(status_code=500, detail="prediction failed") from e
        return {"model": app.state.model.name, "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "predictions": preds}

    return app


app = create_app()
