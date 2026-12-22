# NAFLD Ultrasound Grading

**A Deep Learning Framework for Multi-Class Severity Grading of Nonalcoholic Fatty Liver Disease from Ultrasound Images with Explainability**

B.Sc. CSE thesis, Khulna University. Supervisor: Aminul Islam.
Authors: GM Aman Ullah (220225), Sidratul Muntaha (210208).

The goal is to grade liver fat (steatosis) from B-mode liver ultrasound as
**Normal / Mild / Moderate / Severe** (grade 0–3), and to show what the model looks at with Grad-CAM.
The baseline to beat is the Tahmasebi 2023 AutoML model (~83%, fatty vs normal).

## Results so far

All numbers come from `results/*/metrics.json`. The thesis uses no other source.

| Data | Model | Test | Patients | 4-class accuracy | Fatty vs normal |
|---|---|---|---|---|---|
| Public (Byra + NFLD_Dataset_2) | ResNet-50 | 5-fold CV | 547 | 0.64 | AUC 0.91 |
| Public (Byra + NFLD_Dataset_2) | ResNet-50 | held-out external set | 137 | 0.70 (kappa 0.71) | accuracy 0.93, AUC 0.98 |
| Our hospital scans | BiomedCLIP features + linear classifier | 5-fold CV | 150 | – | AUC 0.71 (95% CI 0.62–0.79) |
| Our hospital scans | Fine-tuned PVT-v2-B2 | 5-fold CV | 150 | – | AUC 0.59–0.64 |

Read these with care:

- **Scanner confound.** The public result partly rests on recognising the scanner. NFLD_Dataset_2 has two
  scanners, and the model calls most scans from the newer one "Moderate" (`results/scanner_confound.json`,
  `src/scanner_confound.py`).
- **Backbone choice matters little.** In cross-validation on the public data, ResNet-50 and DenseNet-121 are within
  about 1 point of each other (DenseNet-121 slightly ahead), and EfficientNet-B0/B3 are a little behind.
- **Frozen features beat fine-tuning on our own scans.** With about 150 patients, a frozen foundation model
  with a linear classifier (`src/probe_features.py`) beats fine-tuning a whole network.

## Setup

Windows, Python 3.10. All commands run from the repo folder in PowerShell. In Command Prompt, write
`.venv\Scripts\python.exe` with backslashes.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

The first run of anything that uses BiomedCLIP downloads about 785 MB of model weights from Hugging Face.
`clean_images.py` uses the `tesseract` OCR program to read on-screen measurements, but only if it is installed;
it isn't required.

Training runs on CPU, but 5-fold ResNet-50 takes hours. A GPU (Google Colab, Kaggle) is much faster.

**Quick check that everything works:** this trains on fake images in a few minutes.

```powershell
.venv/Scripts/python.exe src/synthetic.py data/synthetic
.venv/Scripts/python.exe src/train.py configs/smoke.yaml
```

## Data

Patient images are **never committed**. `data/` and `forms/` are in `.gitignore`. Get the data from the team's
shared drive and place it like this:

| Path | What it is |
|---|---|
| `data/byra/raw/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat` | Byra et al. 2018 public dataset (55 patients, biopsy grades, CC BY 4.0) |
| `data/nfld2/raw/` | NFLD_Dataset_2 (Normal / Benign / Malignant folders) |
| `data/nfld1/raw/` | NFLD_Dataset_1. All of its images are also in NFLD_Dataset_2, so prefer nfld2 |
| `data/dkmg/` | radiologist-graded local scans |
| `data/<hospital folder>/` | raw exports from local hospitals (Gazi, aman, mahi, ...) |

Every training table is a `metadata.csv` with at least `patient_id, view, image_file, us_grade`.
The template is in `configs/metadata_template.csv`. Check a table with:

```powershell
.venv/Scripts/python.exe src/check_data.py data/new/metadata.csv
```

## Pipeline A: public data (main benchmark)

```powershell
# 1. prepare each dataset, then remove on-screen marks and crop to the scan
.venv/Scripts/python.exe src/prepare_byra.py data/byra/raw/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat data/byra
.venv/Scripts/python.exe src/clean_images.py data/byra
.venv/Scripts/python.exe src/prepare_nfld2.py data/nfld2/raw data/nfld2
.venv/Scripts/python.exe src/clean_images.py data/nfld2

# 2. join them into one table
.venv/Scripts/python.exe src/combine_datasets.py data/combined data/byra/clean data/nfld2/clean data/dkmg/clean

# 3. 5-fold patient-level cross-validation (development patients only)
.venv/Scripts/python.exe src/train.py configs/combined.yaml

# 4. ONCE, at the end: train on all development patients and test on the external set
.venv/Scripts/python.exe src/train.py configs/combined.yaml --final

# 5. explain and check
.venv/Scripts/python.exe src/gradcam.py configs/combined.yaml
.venv/Scripts/python.exe src/curves.py configs/combined.yaml
.venv/Scripts/python.exe src/leakage_check.py configs/combined.yaml data/nfld2/raw
```

To compare backbones, swap the config for `combined_densenet121.yaml`, `combined_efficientnet_b0.yaml` or
`combined_efficientnet_b3.yaml`. Results go to `results/<config name>/`.

To grade new scans with the trained model (grade, probabilities, a 0–3 steatosis score, Grad-CAM):

```powershell
.venv/Scripts/python.exe src/predict.py configs/combined.yaml scan1.jpg scan2.png
```

## Pipeline B: our own hospital scans

Raw hospital exports mix every organ and carry patient details on screen. These steps turn them into
de-identified, per-patient liver images.

```powershell
# 1. sort liver from not-liver: BiomedCLIP takes the clear cases, you sort the rest with L / N / B keys
.venv/Scripts/python.exe src/sort_liver.py "data/gazi medical" --auto
.venv/Scripts/python.exe src/sort_liver.py "data/gazi medical"

# 2. de-identify, convert to grey, split two-view screens, group into patients (one folder each)
.venv/Scripts/python.exe src/prepare_images.py --source gazi                   # G001, ... grouped by scan time
.venv/Scripts/python.exe src/prepare_images.py --source mahi                   # M001, ... grouped by file name
.venv/Scripts/python.exe src/prepare_images.py --source aman --src data/aman   # A001, ... one patient per picture
```

`prepare_images.py` writes `data/new/img/<patient>/` and `data/new/metadata.csv`. Re-running one source
replaces only that source's rows and keeps grades already typed in. The screen layouts it knows are the
Samsung (Gazi, aman) and GE Voluson E8 (mahi) exports.

Then the radiologist grades each patient. Two tools help, but **neither output is ground truth**:

- `src/guess_grade.py` sorts patients into rough grades 1/2/3 from brightness measures.
- `src/suggest_grades.py` gives model-suggested grades.

Build the training table from the graded folders and test it:

```powershell
.venv/Scripts/python.exe src/build_own.py GRADES_CSV data/own_v2 IMG_DIR [IMG_DIR ...]
.venv/Scripts/python.exe src/probe_features.py configs/own_v2_probe.yaml biomedclip results/probe/own
.venv/Scripts/python.exe src/train.py configs/own_v2_binary_pvt_v2_b2.yaml
```

## Scripts

| Script | What it does |
|---|---|
| **Data preparation** | |
| `sort_liver.py` | Sort abdominal pictures into liver / not liver (BiomedCLIP + manual key-press review) |
| `prepare_images.py` | Hospital exports → de-identified grey liver images, one folder per patient |
| `prepare_byra.py`, `prepare_nfld1.py`, `prepare_nfld2.py` | Public datasets → images + `metadata.csv` |
| `clean_images.py` | Remove calipers, labels and dialogs; crop to the scan sector |
| `caliper_dots.py` | Remove grey dotted caliper lines from dk mg exports |
| `combine_datasets.py` | Join cleaned datasets into one training table |
| `build_own.py` | Training table for our own graded patients |
| `check_data.py` | Validate a `metadata.csv` and count patients per grade |
| `synthetic.py` | Fake patients for smoke-testing the pipeline only |
| **Training and evaluation** | |
| `dataset.py`, `models.py` | Patient-level splits and dataset; timm backbones with two-phase fine-tuning |
| `train.py` | 5-fold CV, or `--final` for the one-time external test |
| `evaluate.py` | Accuracy, sensitivity, specificity, per-class F1, Cohen's kappa, AUC, confusion matrix, bootstrap CIs |
| `predict.py` | Grade raw scans end to end with Grad-CAM |
| `gradcam.py` | Grad-CAM figures for the final model |
| `curves.py` | Learning curves for fold 1 |
| `compare_cv.py` | Pool out-of-fold predictions from several CV runs |
| `probe_features.py`, `probe_checks.py` | Frozen BiomedCLIP / DINOv3 features + linear classifier, and its confound checks |
| **Checks: is the model looking at the liver?** | |
| `leakage_check.py` | Does near-duplicate leakage inflate the external result? |
| `scanner_confound.py` | How much of the result rests on recognising the scanner? |
| `shortcut_check.py` | Does the grade change with brightness or resolution alone? |
| `brightness_baseline.py`, `region_features.py` | No-learning baselines: brightness and liver-vs-vessel measures |
| `mark_regions.py`, `auto_regions.py`, `build_liver_crops.py` | Mark liver / gallbladder / vessel regions; liver-only crops |
| **Grading help (not ground truth)** | |
| `guess_grade.py` | Rough 1/2/3 grades from image measures, for pre-sorting |
| `suggest_grades.py`, `match_online.py` | Model-suggested grades and a second opinion from labelled online images |

## Repository layout

```
configs/    experiment configs (*.yaml), digit templates, include/exclude lists
notes/      paper summaries and comparison table
papers/     baseline papers
proposal/   thesis proposal (.md, .docx, .pptx)
results/    metrics.json, predictions and splits for every run (images are regenerated, not committed)
src/        all code
thesis/     LaTeX source (main.tex, chapters/, figures/, refs.bib)
```

## Rules

- **Split by patient, never by image.** Images of one patient never sit on both sides of a split.
- **Touch the external test set once**, at the end, with `train.py --final`. No model choice is made on it.
- **Fatty vs normal means Normal vs Mild + Moderate + Severe** when comparing with the baseline.
- **Thesis numbers come only from `results/*/metrics.json`.**
- **Ground truth is the radiologist's ultrasound grade** (`us_grade`). Byra uses biopsy grades. No MRI-PDFF is
  available.
- **Patient data never goes in git:** no images, no reports, no filled-in forms.
