NIH_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia",
]

# The 5 CheXpert "competition" findings (radiologist-labelled validation set exists for these).
CHEXPERT_LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]

# ieee8023/covid-chestxray-dataset: labels derived from the hierarchical `finding` column.
# "Pneumonia" itself is positive in ~96% of images, so it is not a useful output; instead:
COVID_CXR_LABELS = ["COVID-19", "Other viral", "Bacterial", "Fungal", "No pneumonia"]


def covid_cxr_labels(finding: str) -> dict[str, int]:
    f = str(finding)
    viral = "Viral" in f
    covid = "COVID-19" in f
    return {
        "COVID-19": int(covid),
        "Other viral": int(viral and not covid),
        "Bacterial": int("Bacterial" in f),
        "Fungal": int("Fungal" in f),
        "No pneumonia": int("Pneumonia" not in f),   # Tuberculosis or No Finding
    }
