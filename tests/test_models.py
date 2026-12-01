import json

import pytest

from ksent import baseline, train_transformer
from ksent.predict import load_model, predict


def test_baseline_trains_and_predicts(tiny_nsmc, tmp_path):
    out = tmp_path / "base"
    baseline.main(["--train", str(tiny_nsmc), "--test", str(tiny_nsmc), "--out", str(out)])
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["test"]["accuracy"] > 0.9  # trivially separable toy data
    m = load_model("baseline", out)
    res = predict(m, ["정말 재밌어요", "돈 아깝다 최악"])
    assert [r["label"] for r in res] == ["positive", "negative"]
    assert all(0.5 <= r["confidence"] <= 1 for r in res)


def test_transformer_from_scratch_end_to_end(tiny_nsmc, tmp_path):
    out = tmp_path / "tr"
    train_transformer.main([
        "--from-scratch", "--train", str(tiny_nsmc), "--test", str(tiny_nsmc), "--out", str(out),
        "--epochs", "1", "--hidden", "32", "--layers", "1", "--heads", "2", "--vocab-size", "200",
        "--batch-size", "16",
    ])
    metrics = json.loads((out / "metrics.json").read_text())
    assert {"validation", "test", "history"} <= metrics.keys()
    m = load_model("transformer", out)
    res = predict(m, ["좋아요", "별로다"])
    assert len(res) == 2 and all(r["label"] in {"positive", "negative"} for r in res)


def test_unknown_model_kind():
    with pytest.raises(ValueError):
        load_model("svm", "x")


def test_missing_artifacts_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model("baseline", tmp_path)
    with pytest.raises(FileNotFoundError):
        load_model("transformer", tmp_path)
