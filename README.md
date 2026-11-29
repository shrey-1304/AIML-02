# medimg — AI-Assisted Medical Imaging \& Diagnosis (Nexvia AI/ML track)

> ⚠️ \\\*\\\*FOR EDUCATION ONLY — NOT FOR CLINICAL USE.\\\*\\\* Not a medical device, not clinically validated.

Chest X-rays are pushed to an **Orthanc** DICOM server → a Python **inference worker** pulls each new study,
runs an **EfficientNet-B0** multi-label classifier and **Grad-CAM**, and stores the result → a **React** viewer shows
the scan, heatmap overlay and per-class confidence, and a radiologist **approves or rejects** it. Every AI
prediction and every human decision goes into an **append-only audit log**. A **MONAI U-Net** segments the lungs.

!\[architecture](docs/figures/architecture.png)

## Results (real training, saved in `trained\\\_models/` and `metrics/`)

|Model|Data|Result|
|-|-|-|
|EfficientNet-B0 classifier|657 real CXRs / 407 patients; test 142 images / 81 patients|**COVID-19 AUROC 0.692** (95% CI 0.584–0.787) · **Bacterial AUROC 0.819** (0.623–0.967)|
|MONAI 2D lung U-Net|191 image–mask pairs; val 40 images / 23 patients|**Dice 0.957**, IoU 0.918|
|Reproducibility|two independent training runs|**bit-identical** weights, logs and predictions|
|Tests|`pytest -v`|**11 passed**|

Details, subgroup (bias) results and caveats: [`docs/RESULTS.md`](docs/RESULTS.md) · [`docs/MODEL\\\_CARD.md`](docs/MODEL_CARD.md).
Rare classes (Other viral, Fungal, No pneumonia) have ≤ 6 test positives, so their AUROCs are not interpretable.

## Dataset

[ieee8023/covid-chestxray-dataset](https://github.com/ieee8023/covid-chestxray-dataset) (Cohen et al., 2020):
real frontal chest X-rays with patient IDs, findings and lung masks. Five labels are derived from the hierarchical
finding: COVID-19, Other viral, Bacterial, Fungal, No pneumonia. Patient-level split; images with
no-derivatives licences are excluded. See [`data/README.md`](data/README.md) for attribution and why this dataset
was used instead of NIH/CheXpert (those loaders are still in `medimg/data/prepare\\\_cxr.py`).

## Milestones → code

|Milestone|Where|
|-|-|
|1. Public data + DICOM|`medimg/data/prepare\\\_cxr.py`, `medimg/dicom\\\_io.py` (modality LUT → VOI LUT → MONOCHROME1)|
|2. Preprocess + DVC|`medimg/data/transforms.py` (MONAI), `dvc.yaml`, `params.yaml`|
|3. Classification + U-Net|`medimg/train\\\_cls.py`, `medimg/models.py`, `medimg/train\\\_lung\\\_seg.py` (trained); `medimg/train\\\_seg.py` (3D MSD, not trained here)|
|4. Grad-CAM|`medimg/gradcam.py` (hooks, from scratch)|
|5. Orthanc + inference service|`service/worker.py`, `service/inference.py`, `docker-compose.yml`|
|6. React viewer + audit log|`frontend/src/App.jsx`, `service/app.py`, `service/db.py`|
|7. Docker + limits/bias|`docker/`, `frontend/Dockerfile`, `docs/MODEL\\\_CARD.md`|

## 

## \## Model artifacts and DVC

## 

## Large model checkpoints are managed using \[DVC](https://dvc.org/) rather than Git. The actual model files are stored in a Google Drive-backed DVC remote.

## 

## The pretrained EfficientNet-B0 classifier checkpoint is tracked through:

## 

## ```text

## trained\_models/cls\_best.pt.dvc

## ```

## 

## \### Retrieve pretrained models

## 

## After cloning the repository:

## 

## ```bash

## pip install "dvc\[gdrive]"

## dvc pull

## ```

## 

## This retrieves the DVC-tracked model artifacts into their expected local paths.

## 

## \*\*Important:\*\*

## \- GitHub stores source code, documentation and DVC metadata.

## \- Google Drive stores the actual model artifacts.

## \- DVC remote access requires appropriate Google Drive authentication.

## \- No model retraining is required to retrieve an existing checkpoint.

## 

## \### Model tracking

## 

## To track an existing model checkpoint:

## 

## ```bash

## dvc add trained\_models/cls\_best.pt

## dvc push

## ```

## 

Commit the generated `.dvc` pointer file to Git, not the model binary.
Quick start
---

```bash
python -m venv .venv \\\&\\\& source .venv/bin/activate
pip install torch torchvision \\\&\\\& pip install -r requirements.txt
make test              # 11 tests
make use-pretrained    # loads trained\\\_models/, re-scores test set + lung val set -> MATCH (no training)
make up                # docker compose: orthanc :8042, api :8000, viewer :3000
make demo-upload       # sends 5 test-split X-rays to Orthanc as DICOM
```

Retrain from scratch (deterministic; CPU is fine, ≈ 6 min classifier + 5 min U-Net):

```bash
make data              # partial clone of the dataset (\\\~350 MB)
make processed         # data/processed/cxr  (or: dvc repro prepare\\\_cxr)
make train-cls         # trained\\\_models/cls\\\_best.pt + per-epoch log
make train-seg         # trained\\\_models/lung\\\_unet.pt + per-epoch log
python -m medimg.report\\\_figures   # docs/figures/\\\*
dvc metrics show
```

Without Docker: run Orthanc locally (`apt install orthanc`, config in `docker-compose.yml` env), then
`uvicorn service.app:app --port 8000` and `cd frontend \\\&\\\& npm install \\\&\\\& npm run dev`.
Optional env: `FRONTEND\\\_DIST=frontend/dist` serves the built viewer from the API; `SWAGGER\\\_UI\\\_DIR` serves Swagger UI
assets locally (offline machines).

## Repository map

```
medimg/            data prep, transforms, models, Grad-CAM, DICOM I/O, training, evaluation, figures
service/           FastAPI app, Orthanc client, worker, SQLite (append-only audit)
frontend/          React + Vite viewer (nginx image for Docker)
trained\_models/    DVC-managed model weights and training artifacts       (README inside)
data/processed/    processed images + labels + split                     (README inside)
metrics/           DVC metrics JSON
docs/              RESULTS, MODEL\\\_CARD, ARCHITECTURE, API, figures, screenshots, PPTX, DOCX
tests/             pytest suite
```

## Documentation

* `docs/medimg\\\_presentation.pptx` — 10-minute presentation
* `docs/medimg\\\_project\\\_report.docx` — full report (problem → limitations)
* `docs/medimg\\\_individual\\\_reflection.docx`
* `docs/RESULTS.md`, `docs/MODEL\\\_CARD.md`, `docs/ARCHITECTURE.md`, `docs/api.md`
* `docs/screenshots/` — pytest run, Swagger UI, viewer, Orthanc (captured from the running system)

**Disclaimer:** for education only, not for clinical use.

