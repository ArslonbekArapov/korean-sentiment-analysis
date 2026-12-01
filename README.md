# 🇰🇷 Korean Sentiment Analysis: TF-IDF baseline vs. Transformer

![CI](https://github.com/ArslonbekArapov/korean-sentiment-analysis/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Classifies Korean movie reviews as **positive** or **negative**. Two models are trained on the
200k-review [NSMC](https://github.com/e9t/nsmc) dataset, compared honestly on the official
50k test set, and served through a validated **FastAPI** endpoint packaged with **Docker**.

> **Key finding:** a well-tuned character n-gram TF-IDF + Logistic Regression model (**86.97%**)
> beat a 7.3M-parameter BERT trained from scratch on CPU (**85.40%**). The difference is statistically
> significant (McNemar p < 1e-29). Without pretraining, a transformer cannot learn enough Korean
> from 130k short reviews. The next step is fine-tuning a *pretrained* Korean model (see below).

## Results (NSMC test set, n = 49,997)

| Model | Accuracy | F1 | ROC-AUC | CPU latency p50 / p95 (1 review) | Train time (4 CPU cores) |
|---|---|---|---|---|---|
| TF-IDF (char 1–4 + word 1–2) + Logistic Regression | **0.8697** | **0.8700** | **0.9411** | **1.3 / 1.7 ms** | 40 s |
| BERT from scratch (4 layers, 256 hidden, 7.3M params, 3 epochs) | 0.8540 | 0.8585 | 0.9335 | 2.8 / 4.5 ms | 45 min |
| Average of both (ensemble) | 0.8715 | 0.8735 | 0.9437 | n/a | n/a |
| KcELECTRA-base fine-tuned | *not run yet* | | | | needs GPU, see [guide](docs/FINETUNE_PRETRAINED.md) |

All numbers above were produced by the code in this repository (`reports/*.json`). The ensemble's
+0.18% over the baseline is **not** statistically significant (McNemar p = 0.08).

<details><summary>Transformer training curve</summary>

| Epoch | Train loss | Val accuracy | Val F1 |
|---|---|---|---|
| 1 | 0.417 | 0.848 | 0.842 |
| 2 | 0.289 | 0.857 | **0.861** ← saved (best val F1) |
| 3 | 0.210 | 0.860 | 0.860 |

Training loss keeps falling while validation F1 stops improving after epoch 2: the model starts to overfit.
</details>

**Where both models fail** ([`reports/error_analysis.md`](reports/error_analysis.md)): sarcasm
("영화 다보고 평점 읽는것이 이영화 최고의 재미 ㅋ": "reading the ratings was the most fun part"),
reviews arguing with other reviewers rather than rating the film, mixed opinions, and noisy labels
("평점조정", "rating adjustment", labelled positive).

## Architecture

```mermaid
flowchart LR
    A[NSMC raw TSV<br/>200k reviews] --> B[data.py<br/>clean, dedupe,<br/>stratified val split]
    B --> C1[baseline.py<br/>TF-IDF char+word<br/>+ Logistic Regression]
    B --> C2[train_transformer.py<br/>WordPiece tokenizer<br/>+ BERT, PyTorch loop]
    C1 --> D[(artifacts/)]
    C2 --> D
    D --> E[compare.py<br/>metrics, latency,<br/>error analysis]
    D --> F[predict.py<br/>unified model wrapper]
    F --> G[api.py FastAPI<br/>/predict, /predict/batch, /health]
    G --> H[Docker container]
    U((Client)) -- JSON --> G
```

## Quick start

```bash
git clone https://github.com/ArslonbekArapov/korean-sentiment-analysis.git
cd korean-sentiment-analysis
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
export PYTHONPATH=src                                   # Windows PowerShell: $env:PYTHONPATH="src"

bash scripts/download_data.sh                           # NSMC, ~19 MB
python -m ksent.baseline                                # ~1 min
python -m ksent.train_transformer --from-scratch        # ~45 min on 4 CPU cores
python -m ksent.compare                                 # writes reports/
pytest -q                                               # 14 tests
```

The trained models are already in `artifacts/`, so you can skip training and go straight to serving.

### Serve the API

```bash
uvicorn ksent.api:app                                   # baseline (default)
MODEL_KIND=transformer uvicorn ksent.api:app            # transformer
```

Open http://localhost:8000/docs for interactive Swagger docs.

```bash
curl -X POST localhost:8000/predict/batch -H "content-type: application/json" \
  -d '{"texts": ["배우들 연기가 너무 좋았고 스토리도 감동적이었어요", "돈 아깝다 진짜 최악", "ㅋㅋㅋ 꿀잼"]}'
```

Real response from the transformer model:

```json
{
  "model": "transformer",
  "latency_ms": 16.14,
  "predictions": [
    {"text": "배우들 연기가 너무 좋았고 스토리도 감동적이었어요", "label": "positive", "positive_probability": 0.9905, "confidence": 0.9905},
    {"text": "돈 아깝다 진짜 최악", "label": "negative", "positive_probability": 0.0108, "confidence": 0.9892},
    {"text": "ㅋㅋㅋ 꿀잼", "label": "positive", "positive_probability": 0.9846, "confidence": 0.9846}
  ]
}
```

Invalid input (empty text, > 1000 characters, batch > 64) returns **HTTP 422**; a model failure returns a clean **HTTP 500**.

### Docker

```bash
docker build -t korean-sentiment .                                          # baseline image
docker build --build-arg MODEL_KIND=transformer -t korean-sentiment:tr .    # adds CPU-only PyTorch
docker run -p 8000:8000 korean-sentiment
```

The baseline image was built and tested (health check, `/predict`, `/predict/batch`, 422 on empty input).
The transformer image variant has not been built yet, because the build environment could not reach
`download.pytorch.org`.

## Project structure

```
├── src/ksent/
│   ├── data.py               # loading, cleaning, splitting NSMC
│   ├── baseline.py           # TF-IDF + Logistic Regression training
│   ├── train_transformer.py  # BERT from scratch OR fine-tune any HF model (plain PyTorch loop)
│   ├── predict.py            # one interface for both models
│   ├── compare.py            # metrics, latency, error analysis
│   ├── metrics.py            # shared evaluation
│   └── api.py                # FastAPI app factory
├── tests/                    # pytest: data, models (end-to-end on toy data), API
├── artifacts/                # trained models + metrics
├── reports/                  # comparison.json, error_analysis.md
├── docs/                     # learning guide, fine-tuning guide, interview questions
├── Dockerfile  Makefile  .github/workflows/ci.yml
```

## Engineering decisions

- **Baseline first.** It is fast, explainable, and turned out to be the best single model here.
- **Character n-grams** handle Korean agglutination (재밌 + 었 + 어요) without a morphological analyser.
- **No test leakage.** The tokenizer and all settings were chosen on train/validation only. The test set was used once, at the end.
- **Best-epoch checkpointing** on validation F1 (a simple form of early stopping).
- **App factory + dependency injection** so API tests run in milliseconds with a fake model.
- **Honest evaluation.** Same metrics code for every model, latency measured, significance tested, failures inspected.

## Limitations and next steps

1. Fine-tune pretrained **KcELECTRA** on a free Colab GPU ([guide](docs/FINETUNE_PRETRAINED.md)). Its authors report roughly 91% on NSMC (not reproduced here yet).
2. Experiment tracking with MLflow; ONNX export for faster CPU inference.
3. Probability calibration; 3-class (neutral) sentiment; sarcasm-focused evaluation set.

## Learn more
- [Learning guide (simple English)](docs/LEARNING_GUIDE.md)
- [Interview questions and exercises](docs/INTERVIEW_QUESTIONS.md)

## Data and license
- Code: [MIT](LICENSE).
- Data: NSMC by Lucy Park, [CC0 1.0](https://github.com/e9t/nsmc). The data is not redistributed here; it is downloaded by `scripts/download_data.sh`.
