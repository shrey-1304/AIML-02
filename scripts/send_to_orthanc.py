
"""Upload demo studies to Orthanc.

PNG/JPG images are wrapped as DICOM Secondary Capture.
Existing .dcm files are sent as-is.

    python scripts/send_to_orthanc.py --from-test-split 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medimg.config import load_params
from medimg.dicom_io import make_secondary_capture
from service.orthanc_client import OrthancClient


def to_dicom(path: Path) -> bytes:
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    if path.suffix.lower() == ".dcm":
        return path.read_bytes()

    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"))

    return make_secondary_capture(
        arr,
        modality="CR",
        patient_id=f"DEMO-{path.stem[:16]}",
        description=path.name[:64],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument(
        "--from-test-split",
        type=int,
        default=0,
        help="send N random images from the processed test split",
    )
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--url", default="http://localhost:8042")
    ap.add_argument("--user", default="orthanc")
    ap.add_argument("--password", default="orthanc")
    a = ap.parse_args()

    if a.from_test_split < 0:
        ap.error("--from-test-split cannot be negative")

    files = list(a.files)

    if a.from_test_split:
        d = load_params()["data"]
        processed_dir = Path(d["processed_dir"])
        labels_path = processed_dir / "labels.csv"

        if not labels_path.exists():
            ap.error(f"Dataset labels not found: {labels_path}")

        df = pd.read_csv(labels_path)

        if "split" not in df.columns or "image" not in df.columns:
            ap.error("labels.csv must contain 'split' and 'image' columns")

        test = df[df["split"] == "test"]

        if a.from_test_split > len(test):
            ap.error(
                f"Requested {a.from_test_split} images, "
                f"but only {len(test)} test images are available"
            )

        test = test.sample(n=a.from_test_split, random_state=a.seed)

        files += [
            processed_dir / "images" / str(name)
            for name in test["image"]
        ]

        metadata_cols = [
            col for col in ("image", "view")
            if col in test.columns
        ]

        label_cols = [
            col for col in test.columns
            if col not in {
                "src", "image", "patient_id", "view",
                "sex", "age", "split"
            }
        ]

        display_cols = metadata_cols + label_cols

        if display_cols:
            print("\nSelected test images:")
            print(test[display_cols].to_string(index=False))

    if not files:
        ap.error("No files given")

    missing = [str(f) for f in files if not f.exists()]
    if missing:
        ap.error("Files not found:\n" + "\n".join(missing))

    client = OrthancClient(a.url, a.user, a.password)

    for f in files:
        result = client.upload(to_dicom(f))
        print(
            f"{f.name}: {result.get('Status')} "
            f"study={result.get('ParentStudy')}"
        )


if __name__ == "__main__":
    main()
