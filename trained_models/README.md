# Trained models (load without retraining: `make use-pretrained`)

| File | What |
|---|---|
| `cls_best.pt` | EfficientNet-B0 classifier, 5 sigmoid outputs. Dict with `state_dict`, `arch`, `labels`, `image_size` (224), per-class `thresholds` (Youden J on validation), `version` = `efficientnet_b0-20261129T082043Z` |
| `cls_training_log.json` | every epoch: lr, train loss, val loss, val mean AUROC, per-class val AUROC, seconds; `best_epoch` 3, `stopped_epoch` 7 (early stopping, patience 4) |
| `cls_metrics.json` | test metrics (same as `metrics/cls_metrics.json`) |
| `test_predictions.csv` | per-image test probabilities + labels, sex, view (used for subgroup analysis) |
| `lung_unet.pt` | MONAI 2D U-Net (channels 16-32-64-128-256, 2 residual units), input 256×256 |
| `lung_seg_training_log.json` | every epoch: train loss, val Dice, val IoU, seconds; best epoch 33 of 40 |
| `lung_seg_metrics.json` | validation Dice / IoU (same as `metrics/lung_seg_metrics.json`) |

Training hardware: 2-core CPU, no GPU. Classifier ≈ 43–51 s/epoch (7 epochs); lung U-Net ≈ 7 s/epoch (282 s total).

Reproducibility: seeds fixed (`seed: 42`), `torch.use_deterministic_algorithms(True)`, single-process data
loading, seeded DataLoader generator, augmentation parameters from a seeded NumPy generator. Two independent training
runs gave bit-identical weights, logs and predictions (`docs/evidence/determinism_check.txt`). `make use-pretrained`
re-scores both saved models and checks the numbers against the saved metrics (output: `MATCH`).

Loading in code:
```python
from medimg.models import load_checkpoint
model, meta = load_checkpoint("trained_models/cls_best.pt")      # meta["labels"], meta["thresholds"]
```
