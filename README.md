# medimg — AI-Assisted Medical Imaging & Diagnosis (Nexvia AI/ML track)

> ⚠️ **FOR EDUCATION ONLY — NOT FOR CLINICAL USE.** Not a medical device, not clinically validated.

Chest X-rays are pushed to an **Orthanc** DICOM server → a Python **inference worker** pulls each new study,
runs an **EfficientNet-B0** multi-label classifier and **Grad-CAM**, and stores the result → a **React** viewer shows
the scan, heatmap overlay and per-class confidence, and a radiologist **approves or rejects** it. Every AI
prediction and every human decision goes into an **append-only audit log**. A **MONAI U-Net** segments the lungs.

![architecture](docs/figures/architecture.png)

## Results (real training, saved in `trained_models/` and `metrics/`)
| Model | Data | Result |
|---|---|---|
| EfficientNet-B0 classifier | 657 real CXRs / 407 patients; test 142 images / 81 patients | **COVID-19 AUROC 0.692** (95% CI 0.584–0.787) · **Bacterial AUROC 0.819** (0.623–0.967) |
| MONAI 2D lung U-Net | 191 image–mask pairs; val 40 images / 23 patients | **Dice 0.957**, IoU 0.918 |
| Reproducibility | two independent training runs | **bit-identical** weights, logs and predictions |
| Tests | `pytest -v` | **11 passed** |

Details, subgroup (bias) results and caveats: [`docs/RESULTS.md`](docs/RESULTS.md) · [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).
Rare classes (Other viral, Fungal, No pneumonia) have ≤ 6 test positives, so their AUROCs are not interpretable.

## Dataset
[ieee8023/covid-chestxray-dataset](https://github.com/ieee8023/covid-chestxray-dataset) (Cohen et al., 2020):
real frontal chest X-rays with patient IDs, findings and lung masks. Five labels are derived from the hierarchical
finding: COVID-19, Other viral, Bacterial, Fungal, No pneumonia. Patient-level split; images with
no-derivatives licences are excluded. See [`data/README.md`](data/README.md) for attribution and why this dataset
was used instead of NIH/CheXpert (those loaders are still in `medimg/data/prepare_cxr.py`).

## Milestones → code
| Milestone | Where |
|---|---|
| 1. Public data + DICOM | `medimg/data/prepare_cxr.py`, `medimg/dicom_io.py` (modality LUT → VOI LUT → MONOCHROME1) |
| 2. Preprocess + DVC | `medimg/data/transforms.py` (MONAI), `dvc.yaml`, `params.yaml` |
| 3. Classification + U-Net | `medimg/train_cls.py`, `medimg/models.py`, `medimg/train_lung_seg.py` (trained); `medimg/train_seg.py` (3D MSD, not trained here) |
| 4. Grad-CAM | `medimg/gradcam.py` (hooks, from scratch) |
| 5. Orthanc + inference service | `service/worker.py`, `service/inference.py`, `docker-compose.yml` |
| 6. React viewer + audit log | `frontend/src/App.jsx`, `service/app.py`, `service/db.py` |
| 7. Docker + limits/bias | `docker/`, `frontend/Dockerfile`, `docs/MODEL_CARD.md` |

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision && pip install -r requirements.txt
make test              # 11 tests
make use-pretrained    # loads trained_models/, re-scores test set + lung val set -> MATCH (no training)
make up                # docker compose: orthanc :8042, api :8000, viewer :3000
make demo-upload       # sends 5 test-split X-rays to Orthanc as DICOM
```

Retrain from scratch (deterministic; CPU is fine, ≈ 6 min classifier + 5 min U-Net):
```bash
make data              # partial clone of the dataset (~350 MB)
make processed         # data/processed/cxr  (or: dvc repro prepare_cxr)
make train-cls         # trained_models/cls_best.pt + per-epoch log
make train-seg         # trained_models/lung_unet.pt + per-epoch log
python -m medimg.report_figures   # docs/figures/*
dvc metrics show
```

Without Docker: run Orthanc locally (`apt install orthanc`, config in `docker-compose.yml` env), then
`uvicorn service.app:app --port 8000` and `cd frontend && npm install && npm run dev`.
Optional env: `FRONTEND_DIST=frontend/dist` serves the built viewer from the API; `SWAGGER_UI_DIR` serves Swagger UI
assets locally (offline machines).

## Repository map
```
medimg/            data prep, transforms, models, Grad-CAM, DICOM I/O, training, evaluation, figures
service/           FastAPI app, Orthanc client, worker, SQLite (append-only audit)
frontend/          React + Vite viewer (nginx image for Docker)
trained_models/    saved weights, per-epoch logs, test predictions        (README inside)
data/processed/    processed images + labels + split                     (README inside)
metrics/           DVC metrics JSON
docs/              RESULTS, MODEL_CARD, ARCHITECTURE, API, figures, screenshots, PPTX, DOCX
tests/             pytest suite
```

## Documentation
* `docs/medimg_presentation.pptx` — 10-minute presentation
* `docs/medimg_project_report.docx` — full report (problem → limitations)
* `docs/medimg_individual_reflection.docx`
* `docs/RESULTS.md`, `docs/MODEL_CARD.md`, `docs/ARCHITECTURE.md`, `docs/api.md`
* `docs/screenshots/` — pytest run, Swagger UI, viewer, Orthanc (captured from the running system)

**Disclaimer:** for education only, not for clinical use.
