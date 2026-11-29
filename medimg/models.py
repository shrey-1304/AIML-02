"""Milestone 3: transfer-learning classifier (DenseNet-121 / EfficientNet-B0).

The model is split into `features` -> post-activation -> pool -> head so Grad-CAM
can hook the last convolutional feature map cleanly (torchvision's DenseNet uses
an in-place ReLU in forward(), which breaks gradient hooks; we avoid that here).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as tvm


class _EffNetFeatures(nn.Module):
    """Exposes EfficientNet's last conv feature map (1280 x H/32 x W/32) as one module for Grad-CAM."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.net._fc = nn.Identity()
        self.net._dropout = nn.Identity()

    def forward(self, x):
        return self.net.extract_features(x)


class CXRClassifier(nn.Module):
    def __init__(self, num_classes: int, arch: str = "densenet121", pretrained: bool = True):
        super().__init__()
        self.arch = arch
        if arch == "densenet121":
            m = tvm.densenet121(weights=tvm.DenseNet121_Weights.DEFAULT if pretrained else None)
            self.features, in_f, self.post = m.features, m.classifier.in_features, nn.ReLU()
        elif arch == "efficientnet_b0":
            # lukemelas/EfficientNet-PyTorch: ImageNet weights are served from GitHub releases
            from efficientnet_pytorch import EfficientNet

            m = EfficientNet.from_pretrained("efficientnet-b0") if pretrained else EfficientNet.from_name("efficientnet-b0")
            in_f = m._fc.in_features
            self.features, self.post = _EffNetFeatures(m), nn.Identity()
        elif arch == "efficientnet_b0_tv":
            m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            self.features, in_f, self.post = m.features, m.classifier[1].in_features, nn.Identity()
        else:
            raise ValueError(f"unsupported arch {arch}")
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(in_f, num_classes)

    @property
    def cam_layer(self) -> nn.Module:
        return self.features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.post(self.features(x))
        return self.head(self.dropout(torch.flatten(self.pool(f), 1)))


def save_checkpoint(path: str | Path, model: CXRClassifier, *, labels, image_size, thresholds=None, metrics=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "arch": model.arch,
        "labels": list(labels),
        "image_size": int(image_size),
        "thresholds": list(thresholds) if thresholds is not None else None,
        "metrics": metrics or {},
        "version": f"{model.arch}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
    }, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = CXRClassifier(len(ck["labels"]), ck["arch"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    meta = {k: v for k, v in ck.items() if k != "state_dict"}
    return model, meta
