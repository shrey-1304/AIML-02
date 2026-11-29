# Processed data (regenerate with `make processed` and `make train-seg`)

## `cxr/` — classification
| File | Content |
|---|---|
| `images/*.png` | 657 frontal chest X-rays, 8-bit grayscale, resized to 224×224 |
| `labels.csv` | `image, patient_id, view, sex, age, finding, license, doi, url, <5 label columns>, split` |
| `meta.json` | label list, image size, per-split image and patient counts, label prevalence |

**Labels** (multi-label, derived from the hierarchical `finding` string in `medimg/labels.py`):
`COVID-19`, `Other viral` (viral, not COVID-19), `Bacterial`, `Fungal`, `No pneumonia` (tuberculosis or "No Finding").
"Pneumonia" alone is positive in ~96% of images, so it is not used as an output.

**Split** — patient-level (no patient appears in two splits), seed 42:

| split | images | patients |
|---|---|---|
| train | 462 | 293 |
| val | 53 | 33 |
| test | 142 | 81 |

Prevalence over all 657 images: COVID-19 68.6%, Bacterial 8.2%, Other viral 4.3%, Fungal 4.0%, No pneumonia 3.8%.

## `lung_seg/` — segmentation
`images/` (256×256 grayscale), `masks/` (0/255), `split.csv` (`image, patient_id, license, split`).
191 image–mask pairs: train 151 images / 91 patients, val 40 images / 23 patients.
