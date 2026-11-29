"""Milestone 3a: multi-label chest X-ray classifier with transfer learning.

    python -m medimg.train_cls             # or: make train-cls / dvc repro train_cls

Writes
  trained_models/cls_best.pt            weights + labels + per-class thresholds + version
  trained_models/cls_training_log.json  per-epoch train loss, val loss, val AUROC; best/early-stop epoch
  trained_models/test_predictions.csv   per-image test probabilities (used for subgroup analysis)
  metrics/cls_metrics.json              per-class test AUROC with bootstrap 95% CI, sens/spec, subgroups
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from medimg.config import load_params
from medimg.data.transforms import CXRDataset, eval_transforms, train_transforms
from medimg.models import CXRClassifier, load_checkpoint, save_checkpoint

MODEL_DIR = Path("trained_models")


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def per_class_auroc(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    out = np.full(y.shape[1], np.nan)
    for j in range(y.shape[1]):
        if len(np.unique(y[:, j])) == 2:
            out[j] = roc_auc_score(y[:, j], p[:, j])
    return out


def bootstrap_ci(y: np.ndarray, p: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float] | None:
    if len(np.unique(y)) < 2:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def youden_thresholds(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    th = np.full(y.shape[1], 0.5)
    for j in range(y.shape[1]):
        if len(np.unique(y[:, j])) == 2:
            fpr, tpr, thr = roc_curve(y[:, j], p[:, j])
            th[j] = float(np.clip(thr[np.argmax(tpr - fpr)], 0.0, 1.0))
    return th


@torch.no_grad()
def predict(model, loader, device, crit=None):
    model.eval()
    ys, ps, loss = [], [], 0.0
    for x, y in loader:
        logits = model(x.to(device))
        if crit is not None:
            loss += crit(logits, y.to(device)).item() * len(y)
        ps.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return y, p, loss / max(1, len(y))


def r4(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=None)
    args = ap.parse_args()
    P = load_params(args.params)
    d, c = P["data"], P["cls"]
    seed_everything(c["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    root = Path(d["processed_dir"])
    labels = json.loads((root / "meta.json").read_text())["labels"]
    df = pd.read_csv(root / "labels.csv")
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    if c.get("max_train_samples"):
        tr = tr.sample(n=min(len(tr), c["max_train_samples"]), random_state=c["seed"]).reset_index(drop=True)
    print(f"train={len(tr)} val={len(va)} test={len(te)} labels={labels} device={device}")

    g = torch.Generator().manual_seed(c["seed"])
    kw = dict(batch_size=c["batch_size"], num_workers=c["num_workers"], pin_memory=device.type == "cuda")
    ds_tr = CXRDataset(tr, root / "images", labels, train_transforms(seed=c["seed"]))
    dl_tr = DataLoader(ds_tr, shuffle=True, drop_last=True, generator=g, **kw)
    dl_va = DataLoader(CXRDataset(va, root / "images", labels, eval_transforms()), **kw)
    dl_te = DataLoader(CXRDataset(te, root / "images", labels, eval_transforms()), **kw)

    model = CXRClassifier(len(labels), c["arch"], pretrained=True).to(device)
    prev = tr[labels].to_numpy().mean(0).clip(1e-3, None)
    pos_weight = torch.tensor((1 - prev) / prev, dtype=torch.float32).clamp(max=c["max_pos_weight"])
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c["epochs"])

    ckpt = MODEL_DIR / "cls_best.pt"
    patience = int(c.get("patience", 4))
    best, best_epoch, history = -1.0, 0, []
    for epoch in range(1, c["epochs"] + 1):
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for x, y in tqdm(dl_tr, desc=f"epoch {epoch}/{c['epochs']}", leave=False):
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.item() * len(y)
            n += len(y)
        sched.step()
        yv, pv, vloss = predict(model, dl_va, device, crit)
        aucs = per_class_auroc(yv, pv)
        auc = float(np.nanmean(aucs))
        rec = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": round(running / n, 5),
               "val_loss": round(vloss, 5), "val_mean_auroc": round(auc, 5),
               "val_auroc": {lab: r4(a) for lab, a in zip(labels, aucs)}, "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print({k: v for k, v in rec.items() if k != "val_auroc"})
        if auc > best:
            best, best_epoch = auc, epoch
            save_checkpoint(ckpt, model, labels=labels, image_size=d["image_size"],
                            thresholds=youden_thresholds(yv, pv), metrics={"val_mean_auroc": auc, "epoch": epoch})
        elif epoch - best_epoch >= patience:
            print(f"early stopping at epoch {epoch} (best epoch {best_epoch})")
            break

    log = {"arch": c["arch"], "seed": c["seed"], "params": c, "train_images": len(tr), "val_images": len(va),
           "best_epoch": best_epoch, "stopped_epoch": history[-1]["epoch"], "best_val_mean_auroc": round(best, 5),
           "early_stopped": history[-1]["epoch"] < c["epochs"], "epochs": history}
    (MODEL_DIR / "cls_training_log.json").write_text(json.dumps(log, indent=2))

    model, meta_ck = load_checkpoint(ckpt, device)
    yt, pt, _ = predict(model, dl_te, device)
    th = np.array(meta_ck["thresholds"])
    aucs = per_class_auroc(yt, pt)
    pred = pt >= th
    per_class = {}
    for j, lab in enumerate(labels):
        pos, neg = yt[:, j] == 1, yt[:, j] == 0
        ci = bootstrap_ci(yt[:, j], pt[:, j], seed=c["seed"])
        per_class[lab] = {
            "auroc": r4(aucs[j]), "auroc_ci95": [r4(ci[0]), r4(ci[1])] if ci else None,
            "threshold": r4(th[j]),
            "sensitivity": r4(pred[pos, j].mean()) if pos.any() else None,
            "specificity": r4((~pred[neg, j]).mean()) if neg.any() else None,
            "test_positives": int(pos.sum()), "test_negatives": int(neg.sum()),
        }

    preds = te[["image", "patient_id", "sex", "view", *labels]].copy()
    for j, lab in enumerate(labels):
        preds[f"p_{lab}"] = pt[:, j].round(5)
    preds.to_csv(MODEL_DIR / "test_predictions.csv", index=False)

    subgroups = {}
    for col in ("sex", "view"):
        for val, grp in preds.groupby(col):
            if len(grp) < 10:
                continue
            a = per_class_auroc(grp[labels].to_numpy(), grp[[f"p_{x}" for x in labels]].to_numpy())
            subgroups[f"{col}={val}"] = {"n": int(len(grp)), "mean_auroc": r4(np.nanmean(a)) if np.isfinite(a).any() else None,
                                         "covid_auroc": r4(a[labels.index("COVID-19")]) if "COVID-19" in labels else None}

    metrics = {"model_version": meta_ck["version"], "arch": c["arch"], "test_images": int(len(yt)),
               "test_patients": int(te["patient_id"].nunique()),
               "test_mean_auroc": r4(np.nanmean(aucs)), "best_val_mean_auroc": round(best, 4),
               "best_epoch": best_epoch, "per_class": per_class, "subgroups": subgroups}
    Path("metrics").mkdir(exist_ok=True)
    Path("metrics/cls_metrics.json").write_text(json.dumps(metrics, indent=2))
    (MODEL_DIR / "cls_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "subgroups"}, indent=2))


if __name__ == "__main__":
    main()
