
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from monai.networks.nets import UNet

# Paths
checkpoint_path = Path("trained_models/lung_unet.pt")
image_path = Path(
    "data/processed/lung_seg/images/"
    "streptococcus-pneumoniae-pneumonia-temporal-evolution-1-day1.png"
)
output_path = Path("lung_mask_test.png")

device = torch.device("cpu")

# Load checkpoint
checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False,
)

image_size = int(checkpoint["image_size"])

# Reconstruct trained MONAI U-Net
model = UNet(
    spatial_dims=2,
    in_channels=1,
    out_channels=1,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
)

model.load_state_dict(checkpoint["state_dict"])
model.to(device)
model.eval()

print("MONAI U-Net loaded successfully.")

# Preprocess X-ray
image = Image.open(image_path).convert("L")
image = image.resize(
    (image_size, image_size),
    Image.BILINEAR,
)

image_array = np.asarray(image, dtype=np.float32) / 255.0

tensor = torch.from_numpy(image_array.copy())
tensor = tensor.unsqueeze(0).unsqueeze(0).to(device)

# Run inference
with torch.inference_mode():
    logits = model(tensor)
    probabilities = torch.sigmoid(logits)
    mask = (probabilities > 0.5).float()

# Convert mask to image
mask_array = (
    mask[0, 0]
    .cpu()
    .numpy()
    .astype(np.uint8) * 255
)

Image.fromarray(mask_array).save(output_path)

print("Inference completed.")
print("Input shape:", tuple(tensor.shape))
print("Output shape:", tuple(mask.shape))
print("Predicted lung pixels:", int((mask_array > 0).sum()))
print("Total pixels:", mask_array.size)
print("Mask coverage:", round(float((mask_array > 0).mean() * 100), 2), "%")
print("Saved mask:", output_path.resolve())

# Compare prediction against ground-truth mask
ground_truth_path = Path(
    "data/processed/lung_seg/masks/"
    "streptococcus-pneumoniae-pneumonia-temporal-evolution-1-day1.png"
)

gt = Image.open(ground_truth_path).convert("L")
gt = gt.resize(
    (image_size, image_size),
    Image.NEAREST,
)

gt_array = np.asarray(gt) > 127
pred_array = mask_array > 0

intersection = np.logical_and(pred_array, gt_array).sum()
union = np.logical_or(pred_array, gt_array).sum()

dice = (2 * intersection) / (
    pred_array.sum() + gt_array.sum() + 1e-8
)

iou = intersection / (union + 1e-8)

print("\n--- Segmentation Evaluation ---")
print(f"Dice Coefficient: {dice:.4f}")
print(f"IoU: {iou:.4f}")
