# Architecture

![architecture](figures/architecture.png)  (source: `architecture.html`)

```mermaid
sequenceDiagram
  participant M as Modality / upload script
  participant O as Orthanc
  participant W as Worker (service)
  participant DB as SQLite
  participant UI as React viewer
  participant R as Radiologist
  M->>O: POST /instances (DICOM)
  Note over O: StableAge (5 s) passes
  W->>O: GET /changes?since=cursor
  O-->>W: StableStudy(study-id)
  W->>O: GET /studies/{id}/instances, /instances/{iid}/file
  W->>W: read_dicom -> resize 224 -> EfficientNet-B0 -> sigmoid; Grad-CAM on top class
  W->>DB: INSERT predictions; INSERT audit_log(AI_PREDICTION)
  UI->>DB: GET /api/predictions (via FastAPI)
  R->>UI: Approve / Reject + comment
  UI->>DB: POST /api/predictions/{id}/review -> UPDATE status; INSERT audit_log(APPROVE/REJECT)
```

## Components
| Component | Tech | Responsibility |
|---|---|---|
| `medimg/data` | pandas, PIL, MONAI transforms | patient-level splits, resize, normalise, augment |
| `medimg/models.py` | efficientnet_pytorch, torchvision | EfficientNet-B0 (used) or DenseNet-121 backbone + multi-label head |
| `medimg/train_lung_seg.py` | MONAI | 2D lung U-Net (trained); `train_seg.py` = 3D MSD U-Net (code only) |
| `medimg/gradcam.py` | PyTorch hooks | class activation maps on the last conv block |
| Orthanc | orthancteam/orthanc | DICOM store (REST + C-STORE), stand-in for a hospital PACS |
| `service/` | FastAPI, requests, sqlite3 | polling worker, inference, REST API, audit log |
| `frontend/` | React + Vite, nginx | viewer, overlay, scores, review, audit table |
| DVC | dvc.yaml + params.yaml | reproducible data → model → metrics pipeline |

## Design decisions
* **Pull, not push.** The worker polls Orthanc's `/changes` feed (cursor persisted) instead of an Orthanc
  Lua/Python plugin, so the AI service can crash/restart without losing or duplicating studies
  (instances are also deduplicated by Orthanc ID).
* **Human in the loop by construction.** Every prediction starts as `pending_review`; nothing is "final"
  until a named reviewer acts. The UI shows the per-class decision threshold so confidence isn't over-read.
* **Append-only audit.** SQLite triggers abort UPDATE/DELETE on `audit_log`; it records the model version
  alongside every action, so decisions are traceable to the exact checkpoint.
* **No PHI leaves Orthanc.** The service keeps only technical tags (Modality, UIDs, rows/cols).
* **Same preprocessing in train and serve.** `eval_transforms()` is imported by both.
* **No horizontal flip** augmentation — chest anatomy is not left/right symmetric.
* **Thresholds** per class from Youden's J on the validation split, stored inside the checkpoint.
* **Segmentation is offline** in this version (evaluated with Dice); wiring CT series into the live
  service is listed as a next step.
