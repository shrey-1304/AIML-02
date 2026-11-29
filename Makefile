RAW := data/raw/covid-chestxray-dataset

.PHONY: install data processed train-cls train-seg train use-pretrained test up up-dev demo-upload

install:
	pip install -r requirements.txt

# Raw data: frontal X-rays + lung masks from github.com/ieee8023/covid-chestxray-dataset (~350 MB, partial clone)
data:
	test -d $(RAW) || git clone --filter=blob:none --no-checkout https://github.com/ieee8023/covid-chestxray-dataset.git $(RAW)
	cd $(RAW) && git checkout HEAD -- metadata.csv README.md annotations images

# Regenerates data/processed/cxr (224 px PNGs, labels.csv, meta.json) — same as `dvc repro prepare_cxr`
processed:
	python -m medimg.data.prepare_cxr

train-cls:
	python -m medimg.train_cls

train-seg:
	python -m medimg.train_lung_seg

train: processed train-cls train-seg

# Load the saved weights in trained_models/ and re-score them — no training
use-pretrained:
	python -m medimg.evaluate

test:
	pytest -q

up:
	docker compose up --build

up-dev:
	ALLOW_UNTRAINED=0 docker compose up --build

demo-upload:
	python scripts/send_to_orthanc.py --from-test-split 5
