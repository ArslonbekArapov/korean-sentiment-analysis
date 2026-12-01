"""Baseline: TF-IDF (character + word n-grams) + Logistic Regression.

Character n-grams work well for Korean because words are built from morphemes
glued together (e.g. 재밌었어요 = 재밌 + 었 + 어요). Sub-word character chunks
capture these pieces without needing a Korean morphological analyser.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .data import load_nsmc, train_val_split
from .metrics import classification_report_dict


def build_pipeline(C: float = 4.0, max_features: int = 300_000) -> Pipeline:
    features = FeatureUnion(
        [
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2,
                                      max_features=max_features, sublinear_tf=True)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                      token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)),
        ]
    )
    clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear")
    return Pipeline([("features", features), ("clf", clf)])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the TF-IDF + LR baseline")
    ap.add_argument("--train", default="data/raw/ratings_train.txt")
    ap.add_argument("--test", default="data/raw/ratings_test.txt")
    ap.add_argument("--out", default="artifacts/baseline")
    ap.add_argument("--limit", type=int, default=None, help="use only N training rows (for quick runs)")
    ap.add_argument("--C", type=float, default=4.0)
    args = ap.parse_args(argv)

    train_df, val_df = train_val_split(load_nsmc(args.train))
    if args.limit:
        train_df = train_df.sample(n=min(args.limit, len(train_df)), random_state=0)
    test_df = load_nsmc(args.test, dedupe=False)

    pipe = build_pipeline(C=args.C)
    t0 = time.time()
    pipe.fit(train_df["text"], train_df["label"])
    train_sec = time.time() - t0

    results = {"model": "tfidf_char+word_logreg", "train_rows": len(train_df), "train_seconds": round(train_sec, 1)}
    for name, df in (("validation", val_df), ("test", test_df)):
        prob = pipe.predict_proba(df["text"])[:, 1]
        results[name] = classification_report_dict(df["label"], (prob >= 0.5).astype(int), prob)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
