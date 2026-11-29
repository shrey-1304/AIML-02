"""Model wrapper used by the service: DICOM bytes -> scores + Grad-CAM heatmap."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from medimg.data.transforms import eval_transforms
from medimg.dicom_io import read_dicom
from medimg.gradcam import GradCAM, heatmap_rgba
from medimg.labels import NIH_LABELS
from medimg.models import CXRClassifier, load_checkpoint

log = logging.getLogger(__name__)
SUPPORTED_MODALITIES = {"CR", "DX", "DR"}  # projection radiography (chest X-ray)
DISPLAY_MAX_SIDE = 1024


class UnsupportedStudy(Exception):
    pass


@dataclass
class Prediction:
    scores: dict[str, float]
    thresholds: dict[str, float]
    flagged: list[str]
    top_label: str
    top_score: float
    cam_label: str
    display: np.ndarray          # uint8 HxW, the scan as shown to the reviewer
    heatmap: np.ndarray          # uint8 HxWx4, same size as display
    meta: dict = field(default_factory=dict)


class Engine:
    def __init__(self, model: CXRClassifier, meta: dict, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.labels: list[str] = meta["labels"]
        self.size = int(meta["image_size"])
        th = meta.get("thresholds") or [0.5] * len(self.labels)
        self.thresholds = np.asarray(th, dtype=np.float32)
        self.version: str = meta.get("version", "unknown")
        self.tf = eval_transforms()
        self.cam = GradCAM(self.model, self.model.cam_layer)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu", allow_untrained: bool = False) -> "Engine":
        if Path(path).exists():
            model, meta = load_checkpoint(path, device)
            log.info("loaded model %s from %s", meta.get("version"), path)
            return cls(model, meta, device)
        if not allow_untrained:
            raise FileNotFoundError(f"model checkpoint not found at {path}; train it (dvc repro train_cls) "
                                    "or set ALLOW_UNTRAINED=1 for UI development")
        log.warning("NO CHECKPOINT — using an UNTRAINED model. Predictions are meaningless.")
        model = CXRClassifier(len(NIH_LABELS), "densenet121", pretrained=False)
        return cls(model, {"labels": NIH_LABELS, "image_size": 224, "version": "UNTRAINED-DEV-ONLY"}, device)

    def predict(self, dicom: bytes) -> Prediction:
        img01, meta = read_dicom(dicom)
        if meta.get("Modality") not in SUPPORTED_MODALITIES:
            raise UnsupportedStudy(f"modality {meta.get('Modality')!r} not supported by the CXR model")
        u8 = (img01 * 255).astype(np.uint8)
        small = np.asarray(Image.fromarray(u8).resize((self.size, self.size), Image.BILINEAR), dtype=np.float32)
        x = self.tf(small[None]).unsqueeze(0).to(self.device)

        cam, logits, idx = self.cam(x)  # explains the top-scoring finding
        probs = torch.sigmoid(logits)[0].cpu().numpy()

        h, w = u8.shape
        scale = min(1.0, DISPLAY_MAX_SIDE / max(h, w))
        dh, dw = int(round(h * scale)), int(round(w * scale))
        display = np.asarray(Image.fromarray(u8).resize((dw, dh), Image.BILINEAR)) if scale < 1 else u8

        top = int(np.argmax(probs))
        return Prediction(
            scores={lab: round(float(p), 4) for lab, p in zip(self.labels, probs)},
            thresholds={lab: round(float(t), 4) for lab, t in zip(self.labels, self.thresholds)},
            flagged=[lab for lab, p, t in zip(self.labels, probs, self.thresholds) if p >= t],
            top_label=self.labels[top], top_score=float(probs[top]), cam_label=self.labels[idx],
            display=display, heatmap=heatmap_rgba(cam, (display.shape[0], display.shape[1])), meta=meta,
        )
