"""Milestone 3b: 3D U-Net segmentation with MONAI on a Medical Segmentation Decathlon task.

Default: Task09_Spleen (CT, 41 labelled volumes, ~1.5 GB) — small enough for one GPU.
Download: https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar
(or monai.apps.DecathlonDataset(..., download=True)).

    python -m medimg.train_seg             # or: dvc repro train_seg
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.networks.layers import Norm
from monai.networks.nets import UNet
from monai.transforms import (
    AsDiscrete,
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    LoadImaged,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandShiftIntensityd,
    ScaleIntensityRanged,
    Spacingd,
)
from monai.utils import set_determinism

from medimg.config import load_params


def build_transforms(s: dict, train: bool) -> Compose:
    keys = ["image", "label"]
    t = [
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        Spacingd(keys=keys, pixdim=tuple(s["pixdim"]), mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"], a_min=s["a_min"], a_max=s["a_max"], b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=keys, source_key="image", allow_smaller=True),
    ]
    if train:
        t += [
            RandCropByPosNegLabeld(keys=keys, label_key="label", spatial_size=tuple(s["roi"]), pos=1, neg=1,
                                   num_samples=4, image_key="image", image_threshold=0),
            RandFlipd(keys=keys, prob=0.2, spatial_axis=0),
            RandRotate90d(keys=keys, prob=0.2, max_k=3),
            RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
        ]
    return Compose(t)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=None)
    args = ap.parse_args()
    s = load_params(args.params)["seg"]
    set_determinism(seed=s["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    task = Path(s["task_dir"])
    spec = json.loads((task / "dataset.json").read_text())
    files = [{"image": str(task / e["image"]), "label": str(task / e["label"])} for e in spec["training"]]
    n_classes = len(spec.get("labels", {"0": "bg", "1": "fg"}))
    train_files, val_files = files[: -s["val_cases"]], files[-s["val_cases"]:]
    print(f"{spec.get('name', task.name)}: train={len(train_files)} val={len(val_files)} classes={n_classes}")

    train_ds = CacheDataset(train_files, build_transforms(s, True), cache_rate=1.0, num_workers=s["num_workers"])
    val_ds = CacheDataset(val_files, build_transforms(s, False), cache_rate=1.0, num_workers=s["num_workers"])
    train_loader = DataLoader(train_ds, batch_size=s["batch_size"], shuffle=True, num_workers=s["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=s["num_workers"])

    model = UNet(spatial_dims=3, in_channels=1, out_channels=n_classes, channels=(16, 32, 64, 128, 256),
                 strides=(2, 2, 2, 2), num_res_units=2, norm=Norm.BATCH).to(device)
    loss_fn = DiceLoss(to_onehot_y=True, softmax=True)
    opt = torch.optim.Adam(model.parameters(), s["lr"])
    dice = DiceMetric(include_background=False, reduction="mean")
    post_pred = AsDiscrete(argmax=True, to_onehot=n_classes)
    post_label = AsDiscrete(to_onehot=n_classes)

    best, best_epoch, history = -1.0, -1, []
    ckpt = Path("models/seg_best.pt")
    ckpt.parent.mkdir(exist_ok=True)
    for epoch in range(s["epochs"]):
        model.train()
        t0, epoch_loss = time.time(), 0.0
        for batch in train_loader:
            x, y = batch["image"].to(device), batch["label"].to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
        rec = {"epoch": epoch + 1, "loss": epoch_loss / len(train_loader), "seconds": round(time.time() - t0, 1)}
        if (epoch + 1) % s["val_interval"] == 0:
            model.eval()
            with torch.no_grad():
                for batch in val_loader:
                    x, y = batch["image"].to(device), batch["label"].to(device)
                    out = sliding_window_inference(x, tuple(s["roi"]), 4, model)
                    dice(y_pred=[post_pred(i) for i in decollate_batch(out)],
                         y=[post_label(i) for i in decollate_batch(y)])
                score = float(dice.aggregate().item())
                dice.reset()
            rec["val_dice"] = score
            if score > best:
                best, best_epoch = score, epoch + 1
                torch.save({"state_dict": model.state_dict(), "n_classes": n_classes, "roi": s["roi"],
                            "pixdim": s["pixdim"], "window": [s["a_min"], s["a_max"]]}, ckpt)
        history.append(rec)
        print(rec)

    Path("metrics").mkdir(exist_ok=True)
    Path("metrics/seg_metrics.json").write_text(json.dumps(
        {"task": spec.get("name", task.name), "best_val_dice": round(best, 4), "best_epoch": best_epoch,
         "val_cases": len(val_files), "history": history}, indent=2))
    print(f"best val Dice {best:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
