# Fine-tuning a pretrained Korean model (KcELECTRA) on a free GPU

The numbers in the main README for the transformer come from a **small BERT trained from
scratch on CPU**, because the build environment could not download from Hugging Face.
A pretrained Korean model is expected to do much better (the KcELECTRA authors report
roughly 91% NSMC accuracy on the model card), but **that number has not been reproduced
in this repo yet**. These steps let you reproduce it yourself and replace the "not run"
row in the README with your real result.

## Google Colab (free T4 GPU)

1. Open https://colab.research.google.com → New notebook → Runtime → Change runtime type → **T4 GPU**.
2. Run:

```bash
!git clone https://github.com/ArslonbekArapov/korean-sentiment-analysis.git
%cd korean-sentiment-analysis
!pip install -q -r requirements-dev.txt
!bash scripts/download_data.sh
!PYTHONPATH=src python -m ksent.train_transformer \
    --pretrained beomi/KcELECTRA-base-v2022 \
    --epochs 2 --batch-size 32 --max-len 128 --out artifacts/kcelectra
!cat artifacts/kcelectra/metrics.json
```

Run time on a T4 has not been measured here; expect tens of minutes per epoch.

3. Download `artifacts/kcelectra/metrics.json` and commit it to `reports/`, then update the README table.

## Serving the fine-tuned model

```bash
MODEL_KIND=transformer MODEL_DIR=artifacts/kcelectra uvicorn ksent.api:app
```

Model weights (~500 MB) should not go into git. Upload them to the Hugging Face Hub
(`model.push_to_hub("ArslonbekArapov/kcelectra-nsmc")`) or a GitHub Release.

## Other models to try
| Model id | Size | Note |
|---|---|---|
| `beomi/KcELECTRA-base-v2022` | 110M | trained on Korean comments, good with slang |
| `klue/roberta-base` | 110M | KLUE benchmark model |
| `monologg/koelectra-small-v3-discriminator` | 14M | fast, CPU-friendly |
