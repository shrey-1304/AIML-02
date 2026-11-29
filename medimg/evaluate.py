"""`make use-pretrained`: load the saved models from trained_models/ (no training) and re-score them.

Re-computes test AUROC for the classifier and validation Dice for the lung U-Net from
data/processed/, and checks they match the metrics saved at training time.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from medimg.config import load_params
from medimg.data.transforms import CXRDataset, eval_transforms
from medimg.models import load_checkpoint
from medimg.train_cls import per_class_auroc, predict
from medimg.train_lung_seg import OUT as SEG_DIR
from medimg.train_lung_seg import LungDS, build_unet, evaluate

M = Path("trained_models")


def main() -> int:
    P = load_params()
    root = Path(P["data"]["processed_dir"])
    model, meta = load_checkpoint(M / "cls_best.pt")
    df = pd.read_csv(root / "labels.csv")
    te = df[df.split == "test"].reset_index(drop=True)
    yt, pt, _ = predict(model, DataLoader(CXRDataset(te, root / "images", meta["labels"], eval_transforms()), batch_size=16), "cpu")
    auc = float(np.nanmean(per_class_auroc(yt, pt)))
    saved = json.loads((M / "cls_metrics.json").read_text())["test_mean_auroc"]
    print(f"classifier {meta['version']}: test mean AUROC {auc:.4f} (saved {saved})")

    seg = build_unet()
    seg.load_state_dict(torch.load(M / "lung_unet.pt", weights_only=False)["state_dict"])
    split = pd.read_csv(SEG_DIR / "split.csv")
    dice, iou, _ = evaluate(seg, DataLoader(LungDS(split[split.split == "val"], False, 0), batch_size=8))
    saved_d = json.loads((M / "lung_seg_metrics.json").read_text())["val_mean_dice"]
    print(f"lung U-Net: val Dice {dice:.4f} (saved {saved_d}), IoU {iou:.4f}")
    ok = abs(auc - saved) < 1e-3 and abs(dice - saved_d) < 1e-3
    print("MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
