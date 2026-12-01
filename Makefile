.PHONY: data baseline transformer finetune test serve docker
export PYTHONPATH=src

data:        ; bash scripts/download_data.sh
baseline:    ; python -m ksent.baseline
transformer: ; python -m ksent.train_transformer --from-scratch --epochs 3
finetune:    ; python -m ksent.train_transformer --pretrained beomi/KcELECTRA-base-v2022 --epochs 2 --batch-size 32 --max-len 128
test:        ; pytest -q
serve:       ; uvicorn ksent.api:app --reload
docker:      ; docker build -t korean-sentiment . && docker run -p 8000:8000 korean-sentiment
