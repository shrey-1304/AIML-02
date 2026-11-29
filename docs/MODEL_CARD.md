# Model card — medimg chest X-ray classifier & lung segmenter

> **For education only. Not for clinical use.** Not a medical device; no regulatory clearance; not validated
> prospectively or on any population beyond the public images described here.

## Intended use
Teaching demo of an AI-assisted review workflow: DICOM ingest → model → explanation → human decision → audit.
**Out of scope:** any real patient, triage, screening, or decision support.

## Models
| | Classifier | Lung segmenter |
|---|---|---|
| Architecture | EfficientNet-B0 (ImageNet init), 5 sigmoid outputs | MONAI 2D U-Net, 5 levels, residual units |
| Input | frontal CXR, grayscale → 3 ch, 224×224 | frontal CXR, 256×256 |
| Data | 657 images / 407 patients (ieee8023/covid-chestxray-dataset) | 191 masked images / 114 patients |
| Split | patient-level 462 / 53 / 142 images | patient-level 151 / 40 images |
| Result | COVID-19 AUROC 0.692 (95% CI 0.584–0.787); Bacterial 0.819 (0.623–0.967) | val Dice 0.957, IoU 0.918 |

Full tables: `docs/RESULTS.md`.

## Known limitations
1. **Tiny, imbalanced test set.** 142 images; three of five classes have ≤ 6 positives, so their AUROCs and the
   5-class mean (0.834) are not interpretable. Confidence intervals are wide even for COVID-19 (0.584–0.787).
2. **Source confounding / shortcut learning.** Images come from journal figures, case websites and hospital
   repositories. COVID-19 images mostly come from different sources than other pneumonias, so the model can learn
   *where an image came from* (fonts, arrows, borders, crops, compression). In the demo, the Grad-CAM for the top
   output of study #6 sits on the image border and trachea rather than the lungs (`docs/screenshots/viewer_review.png`);
   the top COVID-19 test image is an annotated journal figure (`docs/figures/gradcam_gallery.png`).
3. **Not a screening population.** Almost every image shows pneumonia; "No pneumonia" has 25 images in total.
   The model cannot tell healthy from sick in any realistic sense.
4. **Overfitting.** Validation loss is lowest at epoch 2 and rises afterwards; model selection by validation AUROC
   on only 53 images is itself noisy. Classes without validation positives keep the 0.5 default threshold, which gives
   low specificity (Fungal 0.27, No pneumonia 0.48).
5. **Low resolution, 8-bit inputs.** Images are re-encoded PNG/JPEG figures resized to 224 px, not original DICOMs
   with full bit depth; the demo wraps them as DICOM Secondary Capture.
6. **Grad-CAM is coarse** (7×7 feature map upsampled) and shows influence, not lesion boundaries.
7. **Calibration** not assessed — a score of 0.8 is not an 80% probability.
8. **Segmentation reference masks** were themselves produced semi-automatically by the dataset authors; Dice
   measures agreement with them, not with a radiologist.

## Bias (measured on the test set, `metrics/cls_metrics.json → subgroups`)
| Subgroup | n | COVID-19 AUROC |
|---|---|---|
| male | 73 | 0.746 |
| female | 55 | 0.620 |
| sex not recorded | 14 | 0.750 |
| AP | 49 | 0.677 |
| PA | 60 | 0.656 |
| AP supine | 33 | 0.452 |

* Lower performance for **female** patients, and chance-level COVID-19 performance on **supine AP** films (typically
  the sickest, ICU patients).
  Groups are small, so these gaps are indicative, but they point the same way as published findings on CXR
  under-performance for under-represented groups.
* The cohort is 63% male among recorded sex (381 M / 228 F; 48 not recorded); recorded ages 18–94 (adults only).
* Race/ethnicity and hospital are not recorded consistently, so those disparities **cannot be measured** here.

## Safeguards in the demo
Human approval required for every prediction · append-only audit log recording model version · disclaimer on every
screen and in API metadata · only technical DICOM tags stored by the service · non-chest-X-ray modalities skipped.
