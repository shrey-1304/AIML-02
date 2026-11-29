# REST API (FastAPI — interactive docs at `/docs`)

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | model version, labels, worker status, last poll error |
| GET | `/api/predictions?status=pending_review\|approved\|rejected&limit=200` | list, newest first |
| GET | `/api/predictions/{id}` | one prediction + its audit trail |
| GET | `/api/predictions/{id}/image` | PNG of the scan (display size, max side 1024) |
| GET | `/api/predictions/{id}/heatmap` | RGBA PNG Grad-CAM overlay, same size as image |
| POST | `/api/predictions/{id}/review` | body `{"action": "approve"\|"reject", "reviewer": "Dr X", "comment": "..."}` |
| GET | `/api/audit?limit=500` | full audit log, newest first |
| POST | `/api/poll` | process new Orthanc studies immediately |
| GET | `/docs` | Swagger UI (OpenAPI at `/openapi.json`) |

Labels returned by the current model: `COVID-19`, `Other viral`, `Bacterial`, `Fungal`, `No pneumonia`.
Screenshots: `screenshots/swagger.png`, `screenshots/swagger_review.png`.

### Prediction object (real response, `GET /api/predictions/6`)
```json
{
  "id": 6,
  "orthanc_study": "2da1696c-6d247f08-f62a7c97-8ab4cf1e-1117f693",
  "orthanc_instance": "a71ade18-554922cc-e8feb3d7-54897e17-3e1d12d9",
  "study_uid": "1.2.826.0.1.3680043.8.498.34471358610512587123586282290929602760",
  "modality": "CR",
  "created_at": "2026-11-29T08:35:12+00:00",
  "model_version": "efficientnet_b0-20261129T082043Z",
  "top_label": "Fungal",
  "top_score": 0.6427711248397827,
  "cam_label": "Fungal",
  "scores": {
    "COVID-19": 0.3933,
    "Other viral": 0.4018,
    "Bacterial": 0.4578,
    "Fungal": 0.6428,
    "No pneumonia": 0.5872
  },
  "thresholds": {
    "COVID-19": 0.357,
    "Other viral": 0.6231,
    "Bacterial": 0.5425,
    "Fungal": 0.5,
    "No pneumonia": 0.5
  },
  "flagged": [
    "COVID-19",
    "Fungal",
    "No pneumonia"
  ],
  "status": "pending_review",
  "image_url": "/api/predictions/6/image",
  "heatmap_url": "/api/predictions/6/heatmap"
}
```

### Audit entry (real row, id 10)
```json
{
  "id": 10,
  "at": "2026-11-29T08:35:28+00:00",
  "prediction_id": 4,
  "action": "REJECT",
  "actor": "Demo Reviewer",
  "comment": "Bacterial and Fungal flags not supported by reference label",
  "model_version": "efficientnet_b0-20261129T082043Z",
  "details": {
    "previous_status": "pending_review",
    "new_status": "rejected",
    "ai_top_label": "Bacterial",
    "ai_top_score": 0.5708799958229065,
    "ai_flagged": [
      "COVID-19",
      "Bacterial",
      "Fungal"
    ]
  }
}
```
Actions: `AI_PREDICTION`, `SKIPPED` (unsupported modality), `APPROVE`, `REJECT`.

## Data
* `data/processed/cxr/labels.csv`: `image, patient_id, view, sex, age, split, <label columns 0/1>`
* `metrics/cls_metrics.json`: per-class AUROC / threshold / sensitivity / specificity, training history
* `metrics/seg_metrics.json`: best validation Dice, per-epoch history
* Orthanc settings: `StableAge=5`, basic auth `orthanc:orthanc` (change for anything non-local)
