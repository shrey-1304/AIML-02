import numpy as np
import pydicom
import io

from medimg.dicom_io import make_secondary_capture, read_dicom


def _gradient():
    return np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (32, 1))


def test_roundtrip_keeps_shape_and_strips_identity():
    raw = make_secondary_capture(_gradient(), modality="CR")
    assert raw[128:132] == b"DICM"
    img, meta = read_dicom(raw)
    assert img.shape == (32, 64) and 0.0 <= img.min() and img.max() <= 1.0
    assert meta["Modality"] == "CR"
    assert "PatientName" not in meta and "PatientID" not in meta
    assert pydicom.dcmread(io.BytesIO(raw)).PatientID == "ANON"


def test_monochrome1_is_inverted():
    g = _gradient()
    m2, _ = read_dicom(make_secondary_capture(g, photometric="MONOCHROME2"))
    m1, _ = read_dicom(make_secondary_capture(g, photometric="MONOCHROME1"))
    assert m2[0, 0] < m2[0, -1]          # dark -> bright
    assert m1[0, 0] > m1[0, -1]          # inverted


def test_covid_cxr_label_mapping():
    from medimg.labels import covid_cxr_labels

    assert covid_cxr_labels("Pneumonia/Viral/COVID-19") == {"COVID-19": 1, "Other viral": 0, "Bacterial": 0, "Fungal": 0, "No pneumonia": 0}
    assert covid_cxr_labels("Pneumonia/Viral/SARS")["Other viral"] == 1
    assert covid_cxr_labels("Pneumonia/Bacterial/Klebsiella")["Bacterial"] == 1
    assert covid_cxr_labels("Tuberculosis")["No pneumonia"] == 1
    assert covid_cxr_labels("No Finding")["No pneumonia"] == 1
