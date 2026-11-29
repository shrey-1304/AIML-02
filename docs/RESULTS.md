# Results

All numbers below are copied from saved artifacts: `metrics/cls_metrics.json`, `metrics/lung_seg_metrics.json`,
`trained_models/*_training_log.json`, `docs/evidence/*.txt`. Hardware: 2-core CPU, no GPU.

## 0. Reproducibility
Training is deterministic: seeds fixed, `torch.use_deterministic_algorithms(True)`, single-process data loading,
seeded DataLoader shuffle, and augmentation parameters drawn from a seeded NumPy generator (`SeededAugment`).
Two independent runs of `make train-cls` and `make train-seg` produced **bit-identical weights** (all 360 classifier
and 63 U-Net tensors), identical per-epoch logs and identical test predictions — `docs/evidence/determinism_check.txt`.

## 1. Chest X-ray classifier (EfficientNet-B0, ImageNet init)
Model version `efficientnet_b0-20261129T082043Z`. Best epoch **3** (val mean AUROC 0.710); early stopping at epoch 7.
Test set: **142 images / 81 patients**, never used for training or model selection.

| Finding | Test AUROC | 95% bootstrap CI | Test positives | Threshold | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| **COVID-19** | **0.692** | 0.584 – 0.787 | 112 | 0.357 | 0.527 | 0.700 |
| **Bacterial** | **0.819** | 0.623 – 0.967 | 10 | 0.543 | 0.800 | 0.727 |
| Other viral | 0.929 | (1 positive — not interpretable) | 1 | 0.623 | 1.000 | 0.688 |
| Fungal | 0.885 | 0.629 – 1.000 | 3 | 0.500 | 1.000 | 0.266 |
| No pneumonia | 0.846 | 0.692 – 0.971 | 6 | 0.500 | 1.000 | 0.478 |

Mean over the 5 classes: 0.834 — **not a meaningful headline**, because three classes have ≤ 6 test positives.
The two classes with ≥ 10 test positives (COVID-19, Bacterial) are the ones to quote; both confidence intervals are
wide. Thresholds come from Youden's J on the 53-image validation set; where the validation set has no positives
for a class, the default 0.5 is used (Fungal, No pneumonia) — which is why their specificities are low.

Training curve (`trained_models/cls_training_log.json`): train loss fell from 1.110 to 0.304 over 7 epochs while
validation loss was lowest at epoch 2 (0.893) and rose to 1.358 by epoch 6 — the model overfits quickly on 462 images.

![](figures/training_curves.png)
![](figures/test_auroc.png)

## 2. Subgroups (bias check on the test set)
| Subgroup | n | COVID-19 AUROC | Mean AUROC (5 classes) |
|---|---|---|---|
| sex = M | 73 | 0.746 | 0.884 |
| sex = F | 55 | 0.620 | 0.782 |
| sex not recorded | 14 | 0.750 | 0.792 |
| view = AP | 49 | 0.677 | 0.711 |
| view = PA | 60 | 0.656 | 0.805 |
| view = AP Supine | 33 | 0.452 | 0.452 |

Subgroups are small, so these gaps are indicative only. COVID-19 performance is lower for female patients and is no
better than chance on supine AP films (typically the sickest patients).

## 3. Lung segmentation (MONAI 2D U-Net)
Validation: **40 images / 23 patients** (patient-level split).
**Mean Dice 0.957**, mean IoU 0.918, median Dice 0.961, worst image Dice 0.846. Best epoch 33 of 40 (no early stop).
Total training time 282 s on CPU.

![](figures/lung_seg_examples.png)

## 4. Explainability
![](figures/gradcam_gallery.png)

* In the demo (`screenshots/viewer_review.png`, study #6, reference label: unspecified pneumonia) the top output is
  Fungal (0.643) and its Grad-CAM concentrates on the **image border and the trachea**, not the lung fields — the model
  is using cues outside the lungs.
* The highest-scoring COVID-19 test image (gallery, top left) is a published figure with a panel letter and drawn
  arrows; the heat falls in the region the arrows mark, so lesion and annotation cannot be separated.
* The dataset is assembled from papers and websites, so image source correlates with label. These observations are
  why the viewer labels the overlay as influence (not a lesion outline) and why every prediction needs a human decision.

## 5. End-to-end demo (real run, `docs/screenshots/`)
6 test-split X-rays were converted to DICOM and pushed to a running Orthanc; the worker picked up all 6 via
`/changes` → `StableStudy` and wrote 6 predictions and 6 `AI_PREDICTION` audit rows. Studies 1–5 are COVID-19 in the
reference labels; study 6 is unspecified pneumonia (none of the five outputs).

| Study | Model flags (score ≥ threshold) | Reviewer decision |
|---|---|---|
| #1 | COVID-19 (0.774) | approved — consistent with reference label |
| #2 | Fungal, No pneumonia (COVID-19 0.26) | rejected — COVID-19 missed, extra flags |
| #3 | COVID-19, Fungal | left pending |
| #4 | COVID-19, Bacterial, Fungal | rejected — Bacterial and Fungal not supported |
| #5 | COVID-19 (0.610) | approved — consistent with reference label |
| #6 | COVID-19, Fungal, No pneumonia | left pending |

Audit log after the demo: 10 rows (6 `AI_PREDICTION`, 2 `APPROVE`, 2 `REJECT`), each with the model version.

## 6. Tests
`pytest -v` → **11 passed** (DICOM round-trip and MONOCHROME1 inversion, label mapping, Grad-CAM on DenseNet and
EfficientNet backbones, engine, idempotent Orthanc worker, review API validation, append-only audit log).
Full output: `docs/evidence/pytest_output.txt`.

## 7. Reload without training
`make use-pretrained` → `test mean AUROC 0.8341 (saved 0.8341)`, `val Dice 0.9568 (saved 0.9568)` → `MATCH`.
