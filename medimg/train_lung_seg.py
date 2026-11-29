"""Milestone 3b (trained here): 2D lung segmentation with a MONAI U-Net on real chest X-rays.

Data: the lung masks published with ieee8023/covid-chestxray-dataset (annotations/lungVAE-masks),
paired with their X-rays. Patient-level train/val split; ND-licensed images excluded.
The 3D U-Net on the Medical Segmentation Decathlon (medimg/train_seg.py) is the full-scale version
of this stage; it needs the MSD download and a GPU.

    python -m medimg.train_lung_seg          # or: make train-seg

Writes data/processed/lung_seg/{images,masks,split.csv}, trained_models/lung_unet.pt,
trained_models/lung_seg_training_log.json, metrics/lung_seg_metrics.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.losses import DiceCELoss
from monai.networks.nets import UNet
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from medimg.config import load_params
from medimg.data.prepare_cxr import patient_mask
from medimg.data.transforms import SeededAugment
from medimg.train_cls import seed_everything

OUT = Path("data/processed/lung_seg")
MODEL_DIR = Path("trained_models")


def build_processed(raw: Path, size: int, seed: int) -> pd.DataFrame:
    meta = pd.read_csv(raw / "metadata.csv")
    meta = meta[~meta["license"].fillna("").str.contains("ND")]
    by_stem = {Path(f).stem: r for f, r in zip(meta["filename"], meta.itertuples())}
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "masks").mkdir(parents=True, exist_ok=True)
    rows = []
    for mp in sorted((raw / "annotations" / "lungVAE-masks").glob("*_mask.png")):
        stem = mp.name[: -len("_mask.png")]
        r = by_stem.get(stem)
        if r is None or not (raw / "images" / r.filename).exists():
            continue
        with Image.open(raw / "images" / r.filename) as im:
            im.convert("L").resize((size, size), Image.BILINEAR).save(OUT / "images" / f"{stem}.png")
        with Image.open(mp) as m:
            mk = (np.asarray(m.convert("L").resize((size, size), Image.NEAREST)) > 127).astype(np.uint8) * 255
        Image.fromarray(mk).save(OUT / "masks" / f"{stem}.png")
        rows.append({"image": f"{stem}.png", "patient_id": str(r.patientid), "license": r.license})
    df = pd.DataFrame(rows)
    df["split"] = np.where(patient_mask(df, 0.2, seed), "val", "train")
    df.to_csv(OUT / "split.csv", index=False)
    return df


class LungDS(Dataset):
    def __init__(self, df: pd.DataFrame, augment: bool, seed: int):
        self.df = df.reset_index(drop=True)
        self.aug = SeededAugment(seed, rotate=0.15, scale=0.1, translate=12.0, p_affine=0.8, p_contrast=0.3,
                                 gamma=(0.8, 1.25), p_noise=0.0) if augment else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        name = self.df.at[i, "image"]
        img = np.asarray(Image.open(OUT / "images" / name), np.float32)[None] / 255.0
        lab = (np.asarray(Image.open(OUT / "masks" / name)) > 127).astype(np.float32)[None]
        if self.aug is not None:
            img, lab = self.aug.paired(img, lab)
        return torch.as_tensor(img, dtype=torch.float32), torch.as_tensor(lab, dtype=torch.float32)


def build_unet() -> UNet:
    return UNet(spatial_dims=2, in_channels=1, out_channels=1, channels=(16, 32, 64, 128, 256),
                strides=(2, 2, 2, 2), num_res_units=2)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    dices, ious = [], []
    for x, y in loader:
        p = (torch.sigmoid(model(x)) > 0.5).float()
        inter = (p * y).sum((1, 2, 3))
        tot = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
        dices += ((2 * inter + 1e-6) / (tot + 1e-6)).tolist()
        ious += ((inter + 1e-6) / (tot - inter + 1e-6)).tolist()
    return float(np.mean(dices)), float(np.mean(ious)), dices


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=None)
    a = ap.parse_args()
    P = load_params(a.params)
    s, raw = P["lung_seg"], Path(P["data"]["raw_dir"])
    seed_everything(s["seed"])
    df = build_processed(raw, s["image_size"], s["seed"])
    tr, va = df[df.split == "train"], df[df.split == "val"]
    print(f"lung seg: train={len(tr)} val={len(va)} images ({df.patient_id.nunique()} patients)")
    g = torch.Generator().manual_seed(s["seed"])
    dl_tr = DataLoader(LungDS(tr, True, s["seed"]), batch_size=s["batch_size"], shuffle=True, generator=g)
    dl_va = DataLoader(LungDS(va, False, s["seed"]), batch_size=s["batch_size"])

    model = build_unet()
    loss_fn = DiceCELoss(sigmoid=True)
    opt = torch.optim.Adam(model.parameters(), s["lr"])
    best, best_epoch, hist = -1.0, 0, []
    MODEL_DIR.mkdir(exist_ok=True)
    for ep in range(1, s["epochs"] + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
        dice, iou, _ = evaluate(model, dl_va)
        hist.append({"epoch": ep, "train_loss": round(tot / n, 5), "val_dice": round(dice, 5),
                     "val_iou": round(iou, 5), "seconds": round(time.time() - t0, 1)})
        print(hist[-1])
        if dice > best:
            best, best_epoch = dice, ep
            torch.save({"state_dict": model.state_dict(), "image_size": s["image_size"], "epoch": ep}, MODEL_DIR / "lung_unet.pt")
        elif ep - best_epoch >= s["patience"]:
            print(f"early stopping at epoch {ep} (best {best_epoch})")
            break

    model.load_state_dict(torch.load(MODEL_DIR / "lung_unet.pt", weights_only=False)["state_dict"])
    dice, iou, per = evaluate(model, dl_va)
    log = {"model": "MONAI UNet 2D (16-256 ch, 2 res units)", "params": s, "train_images": len(tr),
           "val_images": len(va), "best_epoch": best_epoch, "stopped_epoch": hist[-1]["epoch"],
           "early_stopped": hist[-1]["epoch"] < s["epochs"], "epochs": hist}
    (MODEL_DIR / "lung_seg_training_log.json").write_text(json.dumps(log, indent=2))
    m = {"val_mean_dice": round(dice, 4), "val_mean_iou": round(iou, 4), "val_dice_min": round(min(per), 4),
         "val_dice_median": round(float(np.median(per)), 4), "val_images": len(va), "best_epoch": best_epoch}
    Path("metrics").mkdir(exist_ok=True)
    Path("metrics/lung_seg_metrics.json").write_text(json.dumps(m, indent=2))
    (MODEL_DIR / "lung_seg_metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
