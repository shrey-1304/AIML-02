"""Upload demo studies to Orthanc.

PNG/JPG images (e.g. NIH test images) are wrapped as DICOM Secondary Capture
(Modality CR) so the pipeline can be demoed end-to-end; .dcm files are sent as-is.

    python scripts/send_to_orthanc.py data/raw/nih/images/00000013_005.png ...
    python scripts/send_to_orthanc.py --from-test-split 5     # 5 random test images
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medimg.config import load_params  # noqa: E402
from medimg.dicom_io import make_secondary_capture  # noqa: E402
from service.orthanc_client import OrthancClient  # noqa: E402


def to_dicom(path: Path) -> bytes:
    if path.suffix.lower() == ".dcm":
        return path.read_bytes()
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"))
    return make_secondary_capture(arr, modality="CR", patient_id=f"DEMO-{path.stem[:16]}", description=path.name[:64])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--from-test-split", type=int, default=0, help="send N random images from the processed test split")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--url", default="http://localhost:8042")
    ap.add_argument("--user", default="orthanc")
    ap.add_argument("--password", default="orthanc")
    a = ap.parse_args()

    files = list(a.files)
    if a.from_test_split:
        d = load_params()["data"]
        df = pd.read_csv(Path(d["processed_dir"]) / "labels.csv")
        test = df[df.split == "test"].sample(n=a.from_test_split, random_state=a.seed)
        files += [Path(d["processed_dir"]) / "images" / n for n in test["image"]]
        print(test[["image", "view", "finding"]].to_string(index=False))
    if not files:
        ap.error("no files given")

    client = OrthancClient(a.url, a.user, a.password)
    for f in files:
        r = client.upload(to_dicom(f))
        print(f"{f.name}: {r.get('Status')} study={r.get('ParentStudy')}")


if __name__ == "__main__":
    main()
