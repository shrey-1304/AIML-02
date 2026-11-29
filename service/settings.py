from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _bool(v: str | None, default: bool) -> bool:
    return default if v is None else v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    orthanc_url: str = "http://localhost:8042"
    orthanc_user: str = "orthanc"
    orthanc_password: str = "orthanc"
    model_path: str = "trained_models/cls_best.pt"
    lung_seg_model_path: str = "trained_models/lung_unet.pt"
    data_dir: str = "var"
    poll_seconds: float = 5.0
    device: str = "cpu"
    allow_untrained: bool = False     # dev only: start with an untrained head so the UI can be built
    start_worker: bool = True
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    @property
    def db_path(self) -> Path:
        return Path(self.data_dir) / "medimg.sqlite3"

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ.get
        return cls(
            orthanc_url=e("ORTHANC_URL", cls.orthanc_url),
            orthanc_user=e("ORTHANC_USER", cls.orthanc_user),
            orthanc_password=e("ORTHANC_PASSWORD", cls.orthanc_password),
            model_path=e("MODEL_PATH", cls.model_path),
	    lung_seg_model_path=e("LUNG_SEG_MODEL_PATH", cls.lung_seg_model_path),
            data_dir=e("DATA_DIR", cls.data_dir),
            poll_seconds=float(e("POLL_SECONDS", cls.poll_seconds)),
            device=e("DEVICE", cls.device),
            allow_untrained=_bool(e("ALLOW_UNTRAINED"), False),
            start_worker=_bool(e("START_WORKER"), True),
            cors_origins=e("CORS_ORIGINS", cls.cors_origins),
        )
