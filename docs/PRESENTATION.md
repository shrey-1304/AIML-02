# 10-minute presentation — `medimg_presentation.pptx`

Speaker notes for every slide are inside the .pptx (≈ 55 s per slide, 11 slides).

| # | Slide | Key content |
|---|---|---|
| 1 | AI-Assisted Chest X-ray Review | title, education-only notice |
| 2 | The problem | workload · trust · accountability |
| 3 | Data | 657 X-rays / 407 patients; split 462 · 53 · 142 by patient; 191 lung masks; label counts chart |
| 4 | Architecture | `figures/architecture.png` |
| 5 | Method | EfficientNet-B0, MONAI augmentation, weighted BCE, early stopping (best epoch 3, stopped 7), deterministic training, Youden thresholds, lung U-Net |
| 6 | Results | COVID-19 AUROC 0.692 (0.584–0.787) · Bacterial 0.819 (0.623–0.967) · lung Dice 0.957 |
| 7 | Grad-CAM exposes a shortcut | heat on image border/trachea for study #6; annotated journal figure in the test set |
| 8 | Demo | live Orthanc → worker → viewer → approve #1, #5 / reject #2, #4 → audit (10 rows) |
| 9 | API and tests | Swagger (8 endpoints) · pytest 11 passed |
| 10 | Bias and limitations | COVID-19 AUROC by sex and view; limitations list |
| 11 | Challenges and next steps | DICOM LUTs, Grad-CAM hooks, overfitting; NIH/CheXpert with GPU, 3D MSD, calibration |

Demo recording script: run `make up`, `make demo-upload`, open http://localhost:3000, toggle the overlay, approve one
study and reject one with a comment, then show the audit table; optionally show Orthanc Explorer at :8042.
