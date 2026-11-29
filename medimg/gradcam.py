"""Milestone 4: Grad-CAM (Selvaraju et al., 2017), implemented from scratch.

cam = ReLU( sum_k  alpha_k * A_k ),   alpha_k = mean_{i,j} d y_c / d A_k[i,j]

A_k: feature maps of the hooked layer, y_c: logit of the explained class.
Works even if the caller is inside torch.no_grad() (we re-enable grad locally).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self.acts: torch.Tensor | None = None
        self.grads: torch.Tensor | None = None
        self._handle = layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inp, out: torch.Tensor):
        self.acts = out.detach()
        if out.requires_grad:
            out.register_hook(self._save_grad)

    def _save_grad(self, grad: torch.Tensor):
        self.grads = grad.detach()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        """x: (1, C, H, W). Returns (cam HxW in [0,1] numpy, logits (1, K), class_idx)."""
        self.model.zero_grad(set_to_none=True)
        self.grads = None
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits[0].argmax())
            logits[0, class_idx].backward()
        if self.grads is None:
            raise RuntimeError("no gradient reached the CAM layer (are parameters frozen with requires_grad=False?)")
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        self.model.zero_grad(set_to_none=True)
        return cam.cpu().numpy().astype(np.float32), logits.detach(), class_idx

    def remove(self):
        self._handle.remove()


def heatmap_rgba(cam: np.ndarray, out_hw: tuple[int, int] | None = None) -> np.ndarray:
    """Colour-map a [0,1] CAM to RGBA; alpha follows activation so cold regions are transparent."""
    if out_hw is not None and cam.shape != tuple(out_hw):
        im = Image.fromarray((np.clip(cam, 0, 1) * 255).astype(np.uint8))
        cam = np.asarray(im.resize((out_hw[1], out_hw[0]), Image.BILINEAR), dtype=np.float32) / 255.0
    cam = np.clip(cam, 0, 1)
    rgb = (colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    alpha = (cam ** 0.8 * 255).astype(np.uint8)
    return np.dstack([rgb, alpha])
