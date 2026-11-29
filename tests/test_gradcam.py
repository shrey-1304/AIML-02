import numpy as np
import torch

from medimg.gradcam import GradCAM, heatmap_rgba
from medimg.models import CXRClassifier


def _model():
    torch.manual_seed(0)
    return CXRClassifier(3, "densenet121", pretrained=False).eval()


def test_cam_shape_and_range():
    m = _model()
    cam, logits, idx = GradCAM(m, m.cam_layer)(torch.randn(1, 3, 64, 64))
    assert cam.shape == (64, 64)
    assert cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-6
    assert logits.shape == (1, 3)
    assert idx == int(logits[0].argmax())


def test_cam_works_inside_no_grad_and_for_chosen_class():
    m = _model()
    g = GradCAM(m, m.cam_layer)
    with torch.no_grad():
        cam, _, idx = g(torch.randn(1, 3, 64, 64), class_idx=2)
    assert idx == 2 and np.isfinite(cam).all()


def test_heatmap_rgba_resizes_and_alpha_tracks_activation():
    cam = np.zeros((8, 8), np.float32)
    cam[2:4, 2:4] = 1.0
    rgba = heatmap_rgba(cam, (32, 48))
    assert rgba.shape == (32, 48, 4) and rgba.dtype == np.uint8
    assert rgba[..., 3].max() > 200 and rgba[0, 0, 3] == 0


def test_efficientnet_backbone_supports_gradcam():
    m = CXRClassifier(5, "efficientnet_b0", pretrained=False).eval()
    cam, logits, _ = GradCAM(m, m.cam_layer)(torch.randn(1, 3, 96, 96))
    assert cam.shape == (96, 96) and logits.shape == (1, 5)
