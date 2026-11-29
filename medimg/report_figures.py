"""Figures for the report/slides, generated only from saved artifacts (trained_models/, metrics/, data/processed/).

    python -m medimg.report_figures      # -> docs/figures/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from medimg.data.transforms import eval_transforms, load_gray  # noqa: E402
from medimg.gradcam import GradCAM  # noqa: E402
from medimg.models import load_checkpoint  # noqa: E402
from medimg.train_lung_seg import OUT as SEG_DIR  # noqa: E402
from medimg.train_lung_seg import build_unet  # noqa: E402

M, F = Path("trained_models"), Path("docs/figures")
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def curves():
    cls = json.loads((M / "cls_training_log.json").read_text())
    seg = json.loads((M / "lung_seg_training_log.json").read_text())
    e = [r["epoch"] for r in cls["epochs"]]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(e, [r["train_loss"] for r in cls["epochs"]], "o-", label="train loss")
    ax[0].plot(e, [r["val_loss"] for r in cls["epochs"]], "s-", label="val loss")
    ax[0].axvline(cls["best_epoch"], ls="--", c="gray", label=f"best epoch {cls['best_epoch']}")
    ax[0].set(title="Classifier loss (BCE, pos-weighted)", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(e, [r["val_mean_auroc"] for r in cls["epochs"]], "o-", c="C2")
    ax[1].axvline(cls["best_epoch"], ls="--", c="gray")
    ax[1].set(title=f"Validation mean AUROC (n={cls['val_images']})", xlabel="epoch")
    se = [r["epoch"] for r in seg["epochs"]]
    ax[2].plot(se, [r["val_dice"] for r in seg["epochs"]], "o-", ms=3, c="C3", label="val Dice")
    ax2 = ax[2].twinx()
    ax2.plot(se, [r["train_loss"] for r in seg["epochs"]], c="C7", alpha=.6, label="train loss")
    ax[2].set(title=f"Lung U-Net (val n={seg['val_images']})", xlabel="epoch")
    ax[2].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(F / "training_curves.png", dpi=140)


def auroc_bars():
    m = json.loads(Path("metrics/cls_metrics.json").read_text())
    labs = list(m["per_class"])
    a = [m["per_class"][k]["auroc"] for k in labs]
    lo = [a[i] - m["per_class"][k]["auroc_ci95"][0] for i, k in enumerate(labs)]
    hi = [m["per_class"][k]["auroc_ci95"][1] - a[i] for i, k in enumerate(labs)]
    npos = [m["per_class"][k]["test_positives"] for k in labs]
    fig, ax = plt.subplots(figsize=(8, 4))
    cols = ["C0" if n >= 10 else "#bbbbbb" for n in npos]
    ax.bar(labs, a, yerr=[lo, hi], color=cols, capsize=5)
    for i, n in enumerate(npos):
        ax.text(i, 0.03, f"{n} pos", ha="center", color="white" if npos[i] >= 10 else "black", fontsize=10)
    ax.axhline(0.5, ls=":", c="gray")
    ax.set(ylim=(0, 1.18), ylabel="test AUROC (95% bootstrap CI)",
           title=f"Per-class test AUROC — {m['test_images']} images / {m['test_patients']} patients")
    ax.text(0.99, 0.98, "grey = fewer than 10 test positives (not interpretable)", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color="dimgray")
    fig.tight_layout()
    fig.savefig(F / "test_auroc.png", dpi=140)


def subgroups():
    m = json.loads(Path("metrics/cls_metrics.json").read_text())["subgroups"]
    keys = [k for k in m if m[k]["covid_auroc"] is not None]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar([f"{k}\n(n={m[k]['n']})" for k in keys], [m[k]["covid_auroc"] for k in keys], color="C1")
    ax.axhline(0.5, ls=":", c="gray")
    ax.set(ylim=(0, 1), ylabel="COVID-19 AUROC", title="Subgroup performance on the test set (bias check)")
    fig.tight_layout()
    fig.savefig(F / "subgroups.png", dpi=140)


def gradcam_gallery(n=6):
    model, meta = load_checkpoint(M / "cls_best.pt")
    cam = GradCAM(model, model.cam_layer)
    preds = pd.read_csv(M / "test_predictions.csv")
    labs = meta["labels"]
    pick = pd.concat([preds[preds["COVID-19"] == 1].nlargest(3, "p_COVID-19"),
                      preds[preds["COVID-19"] == 0].nsmallest(3, "p_COVID-19")])
    tf = eval_transforms()
    fig, ax = plt.subplots(2, 3, figsize=(13, 9))
    for a, (_, r) in zip(ax.ravel(), pick.iterrows()):
        g = load_gray(Path("data/processed/cxr/images") / r["image"])
        c, logits, idx = cam(tf(g).unsqueeze(0))
        a.imshow(g[0], cmap="gray")
        a.imshow(c, cmap="jet", alpha=0.35)
        truth = ", ".join(k for k in labs if r[k] == 1) or "none of the 5"
        a.set_title(f"label: {truth}\nGrad-CAM for {labs[idx]} (p={torch.sigmoid(logits)[0, idx]:.2f})", fontsize=10)
        a.axis("off")
    fig.suptitle("Grad-CAM on held-out test images (top: highest COVID-19 scores among positives; bottom: lowest among negatives)")
    fig.tight_layout()
    fig.savefig(F / "gradcam_gallery.png", dpi=120)


def lung_examples(n=4):
    net = build_unet()
    net.load_state_dict(torch.load(M / "lung_unet.pt", weights_only=False)["state_dict"])
    net.eval()
    split = pd.read_csv(SEG_DIR / "split.csv")
    val = split[split.split == "val"].reset_index(drop=True)
    rows = []
    with torch.no_grad():
        for name in val["image"]:
            img = np.asarray(Image.open(SEG_DIR / "images" / name), np.float32) / 255
            gt = np.asarray(Image.open(SEG_DIR / "masks" / name)) > 127
            p = torch.sigmoid(net(torch.from_numpy(img)[None, None]))[0, 0].numpy() > 0.5
            d = 2 * (p & gt).sum() / (p.sum() + gt.sum() + 1e-6)
            rows.append((d, name, img, gt, p))
    rows.sort(key=lambda r: r[0])
    sel = [rows[0], rows[len(rows) // 3], rows[2 * len(rows) // 3], rows[-1]]
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
    for a, (d, name, img, gt, p) in zip(ax, sel):
        a.imshow(img, cmap="gray")
        a.contour(gt, levels=[0.5], colors="lime", linewidths=1.5)
        a.contour(p, levels=[0.5], colors="red", linewidths=1.2, linestyles="--")
        a.set_title(f"Dice {d:.3f}", fontsize=11)
        a.axis("off")
    fig.suptitle("Lung U-Net on validation patients — green: reference mask, red dashed: prediction (worst → best)")
    fig.tight_layout()
    fig.savefig(F / "lung_seg_examples.png", dpi=120)


def main():
    F.mkdir(parents=True, exist_ok=True)
    curves()
    auroc_bars()
    subgroups()
    gradcam_gallery()
    lung_examples()
    print("figures written to", F)


if __name__ == "__main__":
    main()
