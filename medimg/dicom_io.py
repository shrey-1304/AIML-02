"""DICOM helpers (Milestone 1: "learn the DICOM format").

A DICOM file = 128-byte preamble + "DICM" + File Meta (group 0002, includes the
Transfer Syntax) + a dataset of (tag, VR, value) elements. Pixels live in
(7FE0,0010) PixelData. To get display-ready pixels you must apply, in order:
  1. Modality LUT  (RescaleSlope/Intercept -> e.g. Hounsfield units for CT)
  2. VOI LUT       (WindowCenter/Width -> the range a radiologist looks at)
  3. Photometric   (MONOCHROME1 means 0 = white, so invert)
Identifying tags (PatientName, BirthDate...) must never leave the PACS: the
service keeps only technical metadata.
"""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.pixels import apply_modality_lut, apply_voi_lut
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

SECONDARY_CAPTURE = "1.2.840.10008.5.1.4.1.1.7"
SAFE_TAGS = ["Modality", "PhotometricInterpretation", "Rows", "Columns", "StudyInstanceUID",
             "SeriesInstanceUID", "SOPInstanceUID", "BodyPartExamined", "ViewPosition"]


def read_dicom(src: bytes | str | Path) -> tuple[np.ndarray, dict]:
    """Return (image float32 HxW in [0,1], de-identified metadata)."""
    ds = pydicom.dcmread(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    arr = ds.pixel_array
    if int(ds.get("SamplesPerPixel", 1)) == 1:
        if arr.ndim == 3:  # multi-frame -> first frame
            arr = arr[0]
        arr = apply_modality_lut(arr, ds)
        if "WindowCenter" in ds or "VOILUTSequence" in ds:
            arr = apply_voi_lut(arr, ds)
    else:
        if arr.ndim == 4:
            arr = arr[0]
        arr = arr.mean(axis=-1)
    arr = arr.astype(np.float32)
    if ds.get("PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr
    lo, hi = np.percentile(arr, [0.5, 99.5])
    arr = np.clip((arr - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    meta = {t: str(ds.get(t, "")) for t in SAFE_TAGS}
    return arr, meta


def make_secondary_capture(img: np.ndarray, *, modality: str = "CR", patient_id: str = "ANON",
                           study_uid: str | None = None, description: str = "medimg demo",
                           photometric: str = "MONOCHROME2") -> bytes:
    """Wrap an 8-bit grayscale image (e.g. an NIH PNG) in a minimal valid DICOM file."""
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if img.ndim == 3:
        img = img[..., 0]
    sop = generate_uid()
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = SECONDARY_CAPTURE
    fm.MediaStorageSOPInstanceUID = sop
    fm.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = fm
    now = datetime.now()
    ds.SOPClassUID, ds.SOPInstanceUID = SECONDARY_CAPTURE, sop
    ds.StudyInstanceUID = study_uid or generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.PatientID, ds.PatientName = patient_id, "Anonymous^Demo"
    ds.Modality, ds.StudyDescription = modality, description
    ds.StudyDate, ds.StudyTime = now.strftime("%Y%m%d"), now.strftime("%H%M%S")
    ds.SeriesNumber, ds.InstanceNumber = 1, 1
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.Rows, ds.Columns = int(img.shape[0]), int(img.shape[1])
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    ds.PixelData = np.ascontiguousarray(img).tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()
