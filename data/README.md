# Data

## Source and attribution
**COVID-19 image data collection** — Joseph Paul Cohen, Paul Morrison, Lan Dao, Karsten Roth, Tim Q. Duong,
Marzyeh Ghassemi. *COVID-19 Image Data Collection: Prospective Predictions Are the Future.* arXiv:2006.11988 (2020).
Repository: https://github.com/ieee8023/covid-chestxray-dataset

Each image carries its own licence and source (journal article, Radiopaedia, SIRM, figshare, …). The per-image
`license`, `doi` and `url` columns are kept in `processed/cxr/labels.csv` so every image remains attributable.
Images whose licence forbids derivatives (`CC BY-NC-ND`, 42 frontal X-rays) are **excluded** because this
repository redistributes resized copies. Non-commercial (`NC`) terms apply: use for education/research only.

The lung masks (`annotations/lungVAE-masks`) were published in the same repository.

## Why this dataset
The project brief lists CheXpert, NIH ChestX-ray14, MIMIC-CXR, RSNA, MSD and LIDC/BraTS. Those are distributed
through Stanford/NIH Box/PhysioNet/Kaggle/AWS, which were not reachable from the build environment used for this
submission; this public GitHub-hosted collection was. The code still supports NIH and CheXpert
(`data.dataset: nih | chexpert` in `params.yaml`) and the 3D MSD pipeline (`medimg/train_seg.py`).

## Layout
| Path | In repo? | How to (re)create |
|---|---|---|
| `raw/covid-chestxray-dataset/` | no (~350 MB) | `make data` (partial git clone) |
| `processed/cxr/` | **yes** | `make processed` (= `dvc repro prepare_cxr`) |
| `processed/lung_seg/` | **yes** | `make train-seg` (written before training) |

## Selection funnel
950 images in metadata → 866 X-rays → 782 frontal (PA/AP/AP Supine/AP Erect) → 699 with a labelled finding
(`todo` removed) → **657 images / 407 patients** after removing ND licences.
Lung segmentation: 210 masks → 202 matched to an image → **191 / 114 patients** after removing ND licences.
