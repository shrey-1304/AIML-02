"""Milestone 2: normalisation + augmentation (MONAI array transforms) and the CXR Dataset.

Inputs are channel-first numpy arrays (1, H, W) loaded with PIL, so the same
`eval_transforms()` is reused verbatim by the inference service.

Note: no horizontal flips — left/right anatomy matters on a chest X-ray
(heart position, dextrocardia), so flipping creates unrealistic images.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.transforms import (
    AdjustContrast,
    Affine,
    Compose,
    EnsureType,
    NormalizeIntensity,
    RepeatChannel,
    ScaleIntensity,
)
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _tail():
    # grayscale -> 3 channels so ImageNet-pretrained weights can be reused
    return [
        RepeatChannel(repeats=3),
        NormalizeIntensity(subtrahend=IMAGENET_MEAN, divisor=IMAGENET_STD, channel_wise=True),
        EnsureType(data_type="tensor", dtype=torch.float32),
    ]


class SeededAugment:
    """Random affine + contrast + noise whose parameters come from an explicit, seeded numpy Generator.

    MONAI 1.6's Rand* transforms did not reproduce across processes here even with set_random_state, so the random
    parameters are drawn from this generator and applied with MONAI's deterministic Affine / AdjustContrast.
    With num_workers=0 and a seeded DataLoader shuffle, every epoch's augmentation is identical between runs.
    """

    def __init__(self, seed: int, rotate: float = 0.17, scale: float = 0.1, translate: float = 10.0,
                 p_affine: float = 0.7, p_contrast: float = 0.3, gamma=(0.8, 1.2), p_noise: float = 0.2,
                 noise_std: float = 0.01):
        self.rng = np.random.default_rng(seed)
        self.rotate, self.scale, self.translate = rotate, scale, translate
        self.p_affine, self.p_contrast, self.gamma = p_affine, p_contrast, gamma
        self.p_noise, self.noise_std = p_noise, noise_std

    def _affine(self):
        r = self.rng
        return dict(rotate_params=float(r.uniform(-self.rotate, self.rotate)),
                    scale_params=tuple(float(1 + r.uniform(-self.scale, self.scale)) for _ in range(2)),
                    translate_params=tuple(float(r.uniform(-self.translate, self.translate)) for _ in range(2)))

    def __call__(self, img):
        img, _ = self.paired(img, None)
        return img

    def paired(self, img, label):
        """Apply the same geometric transform to image and (optional) label mask."""
        r = self.rng
        img = np.asarray(img, dtype=np.float32)
        if r.random() < self.p_affine:
            prm = self._affine()
            img = np.asarray(Affine(**prm, padding_mode="zeros", mode="bilinear", image_only=True)(img), np.float32)
            if label is not None:
                label = np.asarray(Affine(**prm, padding_mode="zeros", mode="nearest", image_only=True)(label), np.float32)
        if r.random() < self.p_contrast:
            img = np.asarray(AdjustContrast(gamma=float(r.uniform(*self.gamma)))(img), np.float32)
        if r.random() < self.p_noise:
            img = img + r.normal(0.0, self.noise_std, img.shape).astype(np.float32)
        return img, label


def train_transforms(seed: int = 42) -> Compose:
    return Compose([ScaleIntensity(minv=0.0, maxv=1.0), SeededAugment(seed), *_tail()])


def eval_transforms() -> Compose:
    return Compose([ScaleIntensity(minv=0.0, maxv=1.0), *_tail()])


def load_gray(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)[None]  # (1, H, W)


class CXRDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_dir: str | Path, labels: list[str], transform: Compose):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.labels = labels
        self.transform = transform
        self.y = self.df[labels].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        x = self.transform(load_gray(self.image_dir / self.df.at[i, "image"]))
        return x, torch.from_numpy(self.y[i])
