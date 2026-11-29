
"""Model wrapper: DICOM bytes -> classification, Grad-CAM and lung segmentation."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from monai.networks.nets import UNet

from medimg.data.transforms import eval_transforms
from medimg.dicom_io import read_dicom
from medimg.gradcam import GradCAM, heatmap_rgba
from medimg.labels import NIH_LABELS
from medimg.models import CXRClassifier, load_checkpoint

log = logging.getLogger(__name__)

SUPPORTED_MODALITIES = {"CR", "DX", "DR"}
DISPLAY_MAX_SIDE = 1024


class UnsupportedStudy(Exception):
    pass


def load_lung_unet(path: str | Path, device: torch.device):
    """Load the trained MONAI 2D lung segmentation model."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Lung segmentation checkpoint not found: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    )

    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device).eval()

    return model, int(checkpoint["image_size"])


@dataclass
class Prediction:
    scores: dict[str, float]
    thresholds: dict[str, float]
    flagged: list[str]
    top_label: str
    top_score: float
    cam_label: str
    display: np.ndarray
    heatmap: np.ndarray
    lung_mask: np.ndarray
    meta: dict = field(default_factory=dict)


class Engine:
    def __init__(
        self,
        model: CXRClassifier,
        meta: dict,
        lung_seg_model: torch.nn.Module,
        lung_seg_size: int,
        device: str = "cpu",
    ):
        self.device = torch.device(device)

        # Classification model
        self.model = model.to(self.device).eval()
        self.labels: list[str] = meta["labels"]
        self.size = int(meta["image_size"])

        th = meta.get("thresholds") or [0.5] * len(self.labels)
        self.thresholds = np.asarray(th, dtype=np.float32)
        self.version = meta.get("version", "unknown")

        self.tf = eval_transforms()
        self.cam = GradCAM(self.model, self.model.cam_layer)

        # Lung segmentation model
        self.lung_seg_model = lung_seg_model.to(self.device).eval()
        self.lung_seg_size = int(lung_seg_size)

    @classmethod
    def load(
        cls,
        path: str | Path,
        lung_seg_path: str | Path,
        device: str = "cpu",
        allow_untrained: bool = False,
    ) -> "Engine":

        # Load classifier
        if Path(path).exists():
            model, meta = load_checkpoint(path, device)
            log.info("Loaded classifier from %s", path)
        else:
            if not allow_untrained:
                raise FileNotFoundError(
                    f"Classifier checkpoint not found: {path}"
                )

            log.warning(
                "Using an UNTRAINED classifier. Predictions are meaningless."
            )

            model = CXRClassifier(
                len(NIH_LABELS),
                "densenet121",
                pretrained=False,
            )

            meta = {
                "labels": NIH_LABELS,
                "image_size": 224,
                "version": "UNTRAINED-DEV-ONLY",
            }

        # Load lung U-Net
        lung_seg_model, lung_seg_size = load_lung_unet(
            lung_seg_path,
            torch.device(device),
        )

        log.info("Loaded lung segmentation model from %s", lung_seg_path)

        return cls(
            model,
            meta,
            lung_seg_model,
            lung_seg_size,
            device,
        )

    def predict(self, dicom: bytes) -> Prediction:
        img01, meta = read_dicom(dicom)

        if meta.get("Modality") not in SUPPORTED_MODALITIES:
            raise UnsupportedStudy(
                f"Modality {meta.get('Modality')!r} is not supported"
            )

        u8 = (img01 * 255).astype(np.uint8)

        # Classification preprocessing
        small = np.asarray(
            Image.fromarray(u8).resize(
                (self.size, self.size),
                Image.BILINEAR,
            ),
            dtype=np.float32,
        )

        x = self.tf(small[None]).unsqueeze(0).to(self.device)

        # Classification and Grad-CAM
        cam, logits, idx = self.cam(x)
        probs = torch.sigmoid(logits)[0].detach().cpu().numpy()

        # Lung segmentation preprocessing
        seg_small = np.asarray(
            Image.fromarray(u8).resize(
                (self.lung_seg_size, self.lung_seg_size),
                Image.BILINEAR,
            ),
            dtype=np.float32,
        ) / 255.0

        seg_x = torch.from_numpy(seg_small.copy())
        seg_x = seg_x.unsqueeze(0).unsqueeze(0).to(self.device)

        # MONAI U-Net inference
        with torch.inference_mode():
            seg_logits = self.lung_seg_model(seg_x)
            seg_probs = torch.sigmoid(seg_logits)
            seg_binary = (seg_probs > 0.5).float()

        seg_array = (
            seg_binary[0, 0]
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

        # Prepare displayed X-ray
        h, w = u8.shape
        scale = min(1.0, DISPLAY_MAX_SIDE / max(h, w))

        dh = int(round(h * scale))
        dw = int(round(w * scale))

        display = (
            np.asarray(
                Image.fromarray(u8).resize(
                    (dw, dh),
                    Image.BILINEAR,
                )
            )
            if scale < 1.0
            else u8
        )

        # Resize binary mask to match displayed X-ray
        lung_mask = np.asarray(
            Image.fromarray(seg_array * 255).resize(
                (display.shape[1], display.shape[0]),
                Image.NEAREST,
            ),
            dtype=np.uint8,
        )

        # Assemble prediction
        top = int(np.argmax(probs))

        return Prediction(
            scores={
                lab: round(float(p), 4)
                for lab, p in zip(self.labels, probs)
            },
            thresholds={
                lab: round(float(t), 4)
                for lab, t in zip(self.labels, self.thresholds)
            },
            flagged=[
                lab
                for lab, p, t in zip(
                    self.labels,
                    probs,
                    self.thresholds,
                )
                if p >= t
            ],
            top_label=self.labels[top],
            top_score=float(probs[top]),
            cam_label=self.labels[idx],
            display=display,
            heatmap=heatmap_rgba(
                cam,
                (display.shape[0], display.shape[1]),
            ),
            lung_mask=lung_mask,
            meta=meta,
        )
