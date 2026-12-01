"""Compare trained models on the NSMC test set: metrics, CPU latency and error examples.

Writes reports/comparison.json and reports/error_analysis.md.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import load_nsmc
from .metrics import classification_report_dict
from .predict import load_model


def batched_proba(model, texts, bs=256):
    return np.concatenate([model.predict_proba(texts[i:i + bs]) for i in range(0, len(texts), bs)])


def single_latency_ms(model, texts, n=200):
    model.predict_proba(texts[:1])  # warm-up
    t = []
    for s in texts[:n]:
        t0 = time.perf_counter()
        model.predict_proba([s])
        t.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": round(float(np.percentile(t, 50)), 2), "p95_ms": round(float(np.percentile(t, 95)), 2)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/raw/ratings_test.txt")
    ap.add_argument("--kinds", nargs="+", default=["baseline", "transformer"])
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)

    df = load_nsmc(a.test, dedupe=False)
    texts, y = df.text.tolist(), df.label.to_numpy()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    report, probs = {}, {}
    for kind in a.kinds:
        m = load_model(kind, f"artifacts/{kind}")
        p = batched_proba(m, texts)
        probs[kind] = p
        report[kind] = {**classification_report_dict(y, (p >= 0.5).astype(int), p), "latency_single_cpu": single_latency_ms(m, texts)}
        print(kind, json.dumps(report[kind]))

    if len(a.kinds) == 2:
        k1, k2 = a.kinds
        c1, c2 = (probs[k1] >= 0.5) == y, (probs[k2] >= 0.5) == y
        ens = (probs[k1] + probs[k2]) / 2
        report["ensemble_avg"] = classification_report_dict(y, (ens >= 0.5).astype(int), ens)
        report["agreement"] = {"both_correct": int((c1 & c2).sum()), f"only_{k1}": int((c1 & ~c2).sum()),
                               f"only_{k2}": int((~c1 & c2).sum()), "both_wrong": int((~c1 & ~c2).sum())}
        rng = np.random.default_rng(0)
        lines = ["# Error analysis (NSMC test set)", "",
                 "Random samples where **both** models were wrong. Label: 1 = positive, 0 = negative.", "",
                 f"| text | true | {k1} P(pos) | {k2} P(pos) |", "|---|---|---|---|"]
        idx = np.flatnonzero(~c1 & ~c2)
        for i in rng.choice(idx, size=min(25, len(idx)), replace=False):
            lines.append(f"| {texts[i].replace('|', '/')} | {y[i]} | {probs[k1][i]:.2f} | {probs[k2][i]:.2f} |")
        (out / "error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k in ("ensemble_avg", "agreement")}, indent=2))


if __name__ == "__main__":
    main()
