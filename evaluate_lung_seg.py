
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from monai.networks.nets import UNet

# Paths
ROOT = Path("data/processed/lung_seg")
CHECKPOINT = Path("trained_models/lung_unet.pt")
DEVICE = torch.device("cpu")

# Load validation split
with open(ROOT / "split.csv", newline="") as f:
    rows = [
        row for row in csv.DictReader(f)
        if row["split"] == "val"
    ]

print(f"Validation images found: {len(rows)}")

# Load trained model
checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False,
)

size = int(checkpoint["image_size"])

model = UNet(
    spatial_dims=2,
    in_channels=1,
    out_channels=1,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
)

model.load_state_dict(checkpoint["state_dict"])
model.to(DEVICE).eval()

print("MONAI U-Net loaded.")

dices = []
ious = []

# Evaluate every validation image
with torch.inference_mode():
    for i, row in enumerate(rows, 1):
        name = row["image"]

        image = Image.open(ROOT / "images" / name).convert("L")
        image = image.resize((size, size), Image.BILINEAR)

        x = np.asarray(image, dtype=np.float32) / 255.0
        x = torch.from_numpy(x.copy()).unsqueeze(0).unsqueeze(0)

        gt = Image.open(ROOT / "masks" / name).convert("L")
        gt = gt.resize((size, size), Image.NEAREST)

        y = np.asarray(gt) > 127

        prediction = torch.sigmoid(model(x.to(DEVICE))) > 0.5
        pred = prediction[0, 0].cpu().numpy()

        intersection = np.logical_and(pred, y).sum()
        pred_sum = pred.sum()
        gt_sum = y.sum()

        dice = (2 * intersection + 1e-6) / (
            pred_sum + gt_sum + 1e-6
        )

        union = np.logical_or(pred, y).sum()
        iou = (intersection + 1e-6) / (union + 1e-6)

        dices.append(float(dice))
        ious.append(float(iou))

        print(
            f"[{i:02d}/{len(rows)}] {name}: "
            f"Dice={dice:.4f}, IoU={iou:.4f}"
        )

# Aggregate metrics
results = {
    "val_images": len(rows),
    "mean_dice": round(float(np.mean(dices)), 4),
    "mean_iou": round(float(np.mean(ious)), 4),
    "min_dice": round(float(np.min(dices)), 4),
    "median_dice": round(float(np.median(dices)), 4),
}

print("\n===== VALIDATION RESULTS =====")
print(json.dumps(results, indent=2))

Path("metrics").mkdir(exist_ok=True)

Path("metrics/lung_seg_revalidation.json").write_text(
    json.dumps(results, indent=2)
)

print("\nSaved: metrics/lung_seg_revalidation.json")
