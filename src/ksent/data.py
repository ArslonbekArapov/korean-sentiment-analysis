"""Loading and cleaning the NSMC (Naver Sentiment Movie Corpus) dataset."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Light normalisation that keeps Korean characters, emoticons and punctuation.

    Korean sentiment often lives in things like "ㅋㅋㅋ" or "ㅠㅠ", so we only
    collapse whitespace and trim; we do NOT strip non-Hangul characters.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    return _WS.sub(" ", text).strip()


def load_nsmc(path: str | Path, dedupe: bool = True) -> pd.DataFrame:
    """Read an NSMC tab-separated file and return a clean DataFrame[text, label]."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `bash scripts/download_data.sh` first."
        )
    df = pd.read_csv(path, sep="\t", quoting=3, dtype={"document": str})
    missing = {"document", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    df = df.rename(columns={"document": "text"})[["text", "label"]]
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].map(normalize)
    df = df[df["text"].str.len() > 0]
    if dedupe:
        df = df.drop_duplicates(subset=["text"])
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def train_val_split(df: pd.DataFrame, val_size: float = 0.1, seed: int = 42):
    """Stratified train/validation split (the official test set is kept untouched)."""
    from sklearn.model_selection import train_test_split

    tr, va = train_test_split(
        df, test_size=val_size, random_state=seed, stratify=df["label"]
    )
    return tr.reset_index(drop=True), va.reset_index(drop=True)
