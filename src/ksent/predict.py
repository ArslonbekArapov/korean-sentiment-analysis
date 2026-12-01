"""Unified inference wrapper for the baseline and transformer models."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from . import LABELS
from .data import normalize


class SentimentModel(Protocol):
    name: str

    def predict_proba(self, texts: list[str]) -> np.ndarray:  # P(positive) per text
        ...


class BaselineModel:
    def __init__(self, model_dir: str | Path):
        import joblib

        path = Path(model_dir) / "model.joblib"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; train with `python -m ksent.baseline`")
        self.pipe = joblib.load(path)
        self.name = "tfidf_logreg"

    def predict_proba(self, texts):
        return self.pipe.predict_proba(texts)[:, 1]


class TransformerModel:
    def __init__(self, model_dir: str | Path, max_len: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not (Path(model_dir) / "config.json").exists():
            raise FileNotFoundError(f"{model_dir} has no config.json; train with `python -m ksent.train_transformer`")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.max_len = max_len
        self.name = "transformer"

    def predict_proba(self, texts):
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        if "token_type_ids" in enc and self.model.config.model_type not in ("bert", "electra"):
            enc.pop("token_type_ids")
        with self.torch.no_grad():
            logits = self.model(**enc).logits
        return self.torch.softmax(logits, -1)[:, 1].numpy()


def load_model(kind: str, model_dir: str | Path) -> SentimentModel:
    if kind == "baseline":
        return BaselineModel(model_dir)
    if kind == "transformer":
        return TransformerModel(model_dir)
    raise ValueError(f"unknown model kind {kind!r}; use 'baseline' or 'transformer'")


def predict(model: SentimentModel, texts: list[str]) -> list[dict]:
    clean = [normalize(t) for t in texts]
    probs = model.predict_proba(clean)
    return [
        {"text": t, "label": LABELS[int(p >= 0.5)], "positive_probability": round(float(p), 4),
         "confidence": round(float(max(p, 1 - p)), 4)}
        for t, p in zip(texts, probs)
    ]


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="+")
    ap.add_argument("--kind", default="baseline", choices=["baseline", "transformer"])
    ap.add_argument("--model-dir", default=None)
    a = ap.parse_args()
    m = load_model(a.kind, a.model_dir or f"artifacts/{a.kind}")
    print(json.dumps(predict(m, a.text), ensure_ascii=False, indent=2))
