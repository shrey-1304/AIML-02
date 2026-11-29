"""Milestones 1-2: build a clean, versionable chest X-ray dataset.

Reads raw NIH ChestX-ray14 or CheXpert-small, converts every image to 8-bit
grayscale at a fixed size, and writes:
  <processed_dir>/images/*.png
  <processed_dir>/labels.csv   (image, patient_id, split, <one column per label>)
  <processed_dir>/meta.json    (label list, dataset, sizes, prevalence)

Splits are PATIENT-LEVEL so the same patient never appears in train and test.
Normalisation and augmentation happen on the fly at training time
(medimg/data/transforms.py) so the stored data stays model-agnostic.

    python -m medimg.data.prepare_cxr        # uses params.yaml
    dvc repro prepare_cxr                    # same, tracked by DVC
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from medimg.config import load_params
from medimg.labels import CHEXPERT_LABELS, COVID_CXR_LABELS, NIH_LABELS, covid_cxr_labels


def patient_mask(df: pd.DataFrame, frac: float, seed: int) -> pd.Series:
    """Boolean mask selecting ~frac of patients (all of their images)."""
    patients = np.array(sorted(df["patient_id"].astype(str).unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    chosen = set(patients[: max(1, int(round(len(patients) * frac)))])
    return df["patient_id"].astype(str).isin(chosen)



def build_nih(raw: Path, labels: list[str], seed: int) -> pd.DataFrame:
    # Support both NIH metadata filenames.
    csv_candidates = [
        raw / "Data_Entry_2017_v2020.csv",
        raw / "Data_Entry_2017.csv",
    ]
    csv_path = next((p for p in csv_candidates if p.exists()), None)

    if csv_path is None:
        raise SystemExit(
            f"NIH metadata CSV not found under {raw}. "
            "Expected Data_Entry_2017_v2020.csv or Data_Entry_2017.csv."
        )

    meta = pd.read_csv(csv_path)

    paths = {p.name: p for p in raw.rglob("*.png")}
    if not paths:
        raise SystemExit(
            f"No PNGs found under {raw}. "
            "Download at least one images_XXX.tar.gz and extract it there."
        )

    meta = meta[meta["Image Index"].isin(paths.keys())].reset_index(drop=True)

    findings = meta["Finding Labels"].str.split("|").map(set)

    sex_col = (
        "Patient Sex"
        if "Patient Sex" in meta.columns
        else "Patient Gender"
    )

    df = pd.DataFrame({
        "src": [str(paths[n]) for n in meta["Image Index"]],
        "image": meta["Image Index"],
        "patient_id": meta["Patient ID"].astype(str),
        "view": meta.get("View Position", pd.Series(["?"] * len(meta))),
        "sex": meta.get(sex_col, pd.Series(["?"] * len(meta))),
        "age": meta.get("Patient Age", pd.Series([np.nan] * len(meta))),
    })

    for lab in labels:
        df[lab] = findings.map(lambda s, lab=lab: int(lab in s))

    test_file = raw / "test_list.txt"
    train_file = raw / "train_val_list.txt"

    if test_file.exists() and train_file.exists():
        test_names = set(test_file.read_text().split())
        train_names = set(train_file.read_text().split())

        overlap = test_names & train_names
        if overlap:
            raise SystemExit(
                f"Official NIH split lists overlap: {len(overlap)} images."
            )

        extracted_names = set(df["image"])
        unlisted = extracted_names - test_names - train_names

        if unlisted:
            raise SystemExit(
                f"{len(unlisted)} extracted images are missing from "
                "the official NIH split lists."
            )

        df["split"] = np.where(
            df["image"].isin(test_names), "test", "train"
        )

    elif test_file.exists() or train_file.exists():
        raise SystemExit(
            "Only one official NIH split file was found. "
            "Both test_list.txt and train_val_list.txt are required."
        )

    else:
        df["split"] = np.where(
            patient_mask(df, 0.2, seed + 1), "test", "train"
        )

    return df



def build_chexpert(raw: Path, labels: list[str], uncertain: str) -> pd.DataFrame:
    frames = []
    for csv, split in [("train.csv", "train"), ("valid.csv", "test")]:  # valid.csv = radiologist-labelled
        d = pd.read_csv(raw / csv)
        d = d[d["Frontal/Lateral"] == "Frontal"].copy()
        d["split"] = split
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)

    def resolve(p: str):
        for base in (raw, raw.parent):
            if (base / p).exists():
                return str(base / p)
        return None

    d["src"] = d["Path"].map(resolve)
    d = d[d["src"].notna()].copy()
    d["patient_id"] = d["Path"].str.extract(r"(patient\d+)")[0]
    d["image"] = d["Path"].str.replace("/", "_", regex=False).str.replace(".jpg", ".png", regex=False)
    d["view"] = d.get("AP/PA", "?")
    d["sex"] = d.get("Sex", "?")
    d["age"] = d.get("Age", np.nan)
    for lab in labels:
        v = d[lab].fillna(0.0).replace(-1.0, 1.0 if uncertain == "ones" else 0.0)
        d[lab] = v.astype(int)
    return d[["src", "image", "patient_id", "view", "sex", "age", "split", *labels]]


def build_covid_cxr(raw: Path, labels: list[str], seed: int, test_frac: float = 0.2) -> pd.DataFrame:
    """ieee8023/covid-chestxray-dataset (GitHub). Frontal X-rays only, labelled findings only,
    no-derivatives (ND) licences excluded because processed copies are redistributed."""
    meta = pd.read_csv(raw / "metadata.csv")
    frontal = {"PA", "AP", "AP Supine", "AP Erect"}
    m = meta[(meta["modality"] == "X-ray") & meta["view"].isin(frontal) & (meta["finding"] != "todo")].copy()
    m = m[~m["license"].fillna("").str.contains("ND")]
    m = m[[(raw / "images" / f).exists() for f in m["filename"]]].reset_index(drop=True)
    rows = [covid_cxr_labels(f) for f in m["finding"]]
    df = pd.DataFrame({
        "src": [str(raw / "images" / f) for f in m["filename"]],
        "image": [Path(f).stem + ".png" for f in m["filename"]],
        "patient_id": m["patientid"].astype(str),
        "view": m["view"], "sex": m["sex"].fillna("?"), "age": m["age"],
        "finding": m["finding"], "license": m["license"], "doi": m["doi"], "url": m["url"],
    })
    for lab in labels:
        df[lab] = [r[lab] for r in rows]
    df["split"] = np.where(patient_mask(df, test_frac, seed + 1), "test", "train")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=None)
    args = ap.parse_args()
    p = load_params(args.params)["data"]

    raw, out = Path(p["raw_dir"]), Path(p["processed_dir"])
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if p["dataset"] == "nih":
        labels = p.get("labels") or NIH_LABELS
        df = build_nih(raw, labels, p["seed"])
    elif p["dataset"] == "chexpert":
        labels = p.get("labels") or CHEXPERT_LABELS
        df = build_chexpert(raw, labels, p.get("chexpert_uncertain", "ones"))
    elif p["dataset"] == "covid_cxr":
        labels = p.get("labels") or COVID_CXR_LABELS
        df = build_covid_cxr(raw, labels, p["seed"])
    else:
        raise SystemExit(f"unknown dataset {p['dataset']}")

    if p.get("max_images") and len(df) > p["max_images"]:
        df = df.sample(n=p["max_images"], random_state=p["seed"]).reset_index(drop=True)

    train = df["split"] == "train"
    vm = patient_mask(df[train], p["val_frac"], p["seed"])
    df.loc[vm[vm].index, "split"] = "val"

    size = int(p["image_size"])

    def convert(row) -> None:
        dst = img_dir / row.image
        if dst.exists():
            return
        with Image.open(row.src) as im:
            im.convert("L").resize((size, size), Image.BILINEAR).save(dst)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(tqdm(ex.map(convert, df.itertuples(index=False)), total=len(df), desc="resize"))

    df.drop(columns=["src"]).to_csv(out / "labels.csv", index=False)
    prevalence = {lab: float(df[lab].mean()) for lab in labels}
    meta = {
        "dataset": p["dataset"],
        "labels": labels,
        "image_size": size,
        "counts": df["split"].value_counts().to_dict(),
        "patients": df.groupby("split")["patient_id"].nunique().to_dict(),
        "prevalence": prevalence,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
