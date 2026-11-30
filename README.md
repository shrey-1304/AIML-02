# medimg — AI-Assisted Medical Imaging

**Nexvia AI/ML track**

> ⚠️ **FOR EDUCATIONAL USE ONLY — NOT FOR CLINICAL USE.** This project is not a medical device and has not been clinically validated. Its outputs must not be used to diagnose or treat patients.

## Overview

medimg is an AI-assisted chest X-ray review pipeline. DICOM studies are received by an **Orthanc** server, then a Python background worker retrieves each stable study and runs three model components:

- **EfficientNet-B0** for multi-label classification
- **Grad-CAM** for visualizing image regions that influence the classifier
- **MONAI 2D U-Net** for lung segmentation

The **FastAPI** service stores predictions and generated images. A **React** viewer displays the original X-ray, Grad-CAM overlay, lung segmentation mask and per-class confidence scores. Reviewers can approve or reject predictions; AI predictions and reviewer decisions are recorded in an append-only audit log.

![System architecture](docs/figures/architecture.png)

## Results

The following results are reported from the saved training and evaluation artifacts in `trained_models/` and `metrics/`.

| Component | Evaluation data | Result |
|---|---|---|
| EfficientNet-B0 classifier | 657 real chest X-rays from 407 patients; test set: 142 images from 81 patients | COVID-19 AUROC: **0.692** (95% CI: 0.584–0.787); Bacterial AUROC: **0.819** (95% CI: 0.623–0.967) |
| MONAI 2D lung U-Net | 191 image-mask pairs; validation set: 40 images from 23 patients | Dice: **0.957**; IoU: **0.918** |
| Reproducibility | Two independent training runs | Bit-identical weights, logs and predictions |
| Automated tests | `pytest -v` | **11 passed** |

See [docs/RESULTS.md](docs/RESULTS.md) for detailed metrics, subgroup analysis, reproducibility evidence and limitations. Rare classifier labels (Other viral, Fungal and No pneumonia) have six or fewer test positives, so their AUROC estimates are not reliably interpretable.

## Dataset

The project uses the [ieee8023/covid-chestxray-dataset](https://github.com/ieee8023/covid-chestxray-dataset) (Cohen et al., 2020), which contains frontal chest X-rays, patient information, findings and lung masks.

Five labels are derived from the hierarchical findings:

- COVID-19
- Other viral
- Bacterial
- Fungal
- No pneumonia

Data splitting is performed at the patient level. Images with no-derivatives licences are excluded. See [data/README.md](data/README.md) for attribution and details about the dataset choice. NIH and CheXpert data loaders are also present in the repository.

## Project structure

| Area | Main files | Purpose |
|---|---|---|
| Data preparation and DICOM | `medimg/data/prepare_cxr.py`, `medimg/dicom_io.py` | Dataset preparation and DICOM image handling, including modality LUT, VOI LUT and MONOCHROME1 handling |
| Preprocessing and DVC | `medimg/data/transforms.py`, `dvc.yaml`, `params.yaml` | Image transforms and reproducible data/model pipeline |
| Classification and segmentation | `medimg/train_cls.py`, `medimg/models.py`, `medimg/train_lung_seg.py` | Classifier and trained lung segmentation model |
| Grad-CAM | `medimg/gradcam.py` | Grad-CAM implementation using hooks |
| Orthanc and inference | `service/worker.py`, `service/inference.py`, `docker-compose.yml` | Study polling, inference and result persistence |
| API and review interface | `service/app.py`, `service/db.py`, `frontend/src/App.jsx` | FastAPI endpoints, audit log and React viewer |
| Deployment and model documentation | `docker/`, `frontend/Dockerfile`, `docs/MODEL_CARD.md` | Container configuration and model limitations |

## Model artifacts and DVC

Large model checkpoints are stored outside Git using [DVC](https://dvc.org/). The configured DVC remote uses Google Drive.

The repository contains these DVC pointer files:

- `trained_models/cls_best.pt.dvc` — EfficientNet-B0 classifier checkpoint
- `trained_models/lung_unet.pt.dvc` — MONAI lung segmentation checkpoint

The checkpoint binaries are not committed directly to Git. After cloning the repository, configure access to the DVC remote and retrieve the model files with:

```bash
dvc pull
```

The Google Drive remote may require DVC authentication. Keep credentials and local DVC authentication files private; do not commit them.

## Quick start

### 1. Create an environment and install dependencies

Install PyTorch and torchvision for your system first. For a CPU-only setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
```

On Windows, activate the environment with:

```bat
.venv\Scripts\activate
```

### 2. Retrieve the trained models

After configuring DVC access to the remote:

```bash
dvc pull
```

### 3. Run tests and load the pretrained models

```bash
make test
make use-pretrained
```

`make test` runs the test suite. `make use-pretrained` evaluates the saved classifier and lung segmentation model against the recorded evaluation metrics; it does not retrain the models.

### 4. Start the application

With Docker Compose:

```bash
make up
```

The services are exposed at:

| Service | Local URL |
|---|---|
| Orthanc | http://localhost:8042 |
| FastAPI | http://localhost:8000 |
| React viewer | http://localhost:3000 |

To upload five test-split X-rays to Orthanc as DICOM:

```bash
make demo-upload
```

### Run without Docker

Run Orthanc locally using the configuration in `docker-compose.yml`. Start the API:

```bash
uvicorn service.app:app --port 8000
```

Then start the frontend in a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Optional environment variables:

- `FRONTEND_DIST=frontend/dist` serves the built frontend through the API.
- `SWAGGER_UI_DIR` points to local Swagger UI assets for offline documentation access.

## Retraining

The training pipeline is designed to be deterministic. The Makefile provides these commands:

```bash
make data
make processed
make train-cls
make train-seg
python -m medimg.report_figures
dvc metrics show
```

- `make data` downloads the selected public chest X-ray dataset subset.
- `make processed` prepares the processed chest X-ray data.
- `make train-cls` trains the classifier.
- `make train-seg` trains the MONAI lung segmentation model.
- `python -m medimg.report_figures` regenerates report figures.
- `dvc metrics show` displays tracked metrics.

Training from scratch is reported to take approximately six minutes for the classifier and five minutes for the U-Net on the documented CPU setup. Actual time depends on hardware.

## Repository map

```text
medimg/             Data preparation, transforms, models, Grad-CAM, DICOM I/O,
                    training, evaluation and figure generation
service/            FastAPI application, Orthanc client, inference worker and SQLite audit log
frontend/           React + Vite viewer
trained_models/     DVC pointers, model metadata, training logs and metrics
data/               Dataset instructions and processed-data documentation
metrics/            Evaluation metrics
docs/               Results, model card, architecture, API docs, figures and project documents
tests/              Automated tests
docker/             Service container configuration
```

## Documentation

- [Results and evaluation](docs/RESULTS.md)
- [Model card](docs/MODEL_CARD.md)
- [Architecture](docs/ARCHITECTURE.md)
- [API documentation](docs/api.md)
- [Project presentation](docs/medimg_presentation.pptx)
- [Project report](docs/medimg_project_report.docx)
- [Individual reflection](docs/medimg_individual_reflection.docx)
- [Screenshots and demo evidence](docs/screenshots/)

---

**Disclaimer:** This project is for educational use only. It is not clinically validated and must not be used for medical diagnosis or treatment.
