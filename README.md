# Netra AI — Explainable Diabetic Retinopathy Screening Prototype

Netra AI is a Computer Vision and Image Processing subject project that classifies
retinal fundus images into the five APTOS diabetic-retinopathy (DR) grades and
provides a Grad-CAM visualization of image regions that influenced a prediction.
It is a research and education prototype, not a medical device or diagnostic
service.

## Important medical limitation

The model has not been clinically validated. Its predictions and Grad-CAM
visualizations may be wrong or misleading. A heatmap is not definitive clinical
evidence. Do not use this project for diagnosis, triage, or treatment decisions;
refer patients to a qualified eye-care professional.

## Dataset

Download the APTOS 2019 Blindness Detection data from the
[Kaggle competition](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data).
The training program expects:

```text
D:\CVIP PROJECT\
├── CVIP DATASET\
│   ├── train.csv
│   ├── train_images\
│   ├── test.csv
│   └── test_images\
└── Hack\
```

By default, the project uses the sibling `CVIP DATASET` folder. To use another
location, pass `--data-dir` to the inspection, training, prediction-test, or
Grad-CAM-test script.

`train.csv` must contain `id_code,diagnosis`. Grades are kept in the original
order:

| Grade | Stage |
|---:|---|
| 0 | No DR |
| 1 | Mild DR |
| 2 | Moderate DR |
| 3 | Severe DR |
| 4 | Proliferative DR |

The inspection script verifies CSV fields, label range, duplicate IDs, missing
or unmatched PNG files, and image readability before writing a report. It also
produces class-count and source-resolution charts.

## Setup (Windows PowerShell)

Use Python 3.11. TensorFlow 2.15.1 is pinned in the requirements for this
project's Windows-compatible environment.

```powershell
Set-Location 'D:\CVIP PROJECT\Hack'
py -3.11 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install --upgrade pip
& '.\.venv\Scripts\python.exe' -m pip install -r .\requirements.txt
$env:PYTHONPATH = "$PWD\src"
```

The first training run downloads EfficientNetB0 ImageNet weights through
Keras. In the verified Windows environment TensorFlow did not expose the
installed NVIDIA GPU, so the recorded run used CPU execution.

## Phase workflow and commands

Run commands from `D:\CVIP PROJECT\Hack` after setup.

### 1. Dataset inspection and exploratory analysis

```powershell
& '.\.venv\Scripts\python.exe' .\scripts\dataset_eda.py
```

The script writes `outputs\dataset_report.json`,
`outputs\dataset_class_distribution.png`, and
`outputs\dataset_image_dimensions.png`.

### 2. Train and evaluate

```powershell
$env:PYTHONPATH = "$PWD\src"
& '.\.venv\Scripts\python.exe' -m dr_app.train
```

Optional arguments include `--epochs`, `--batch-size`, `--image-size`,
`--validation-fraction`, `--data-dir`, `--model-dir`, and `--output-dir`.
Training uses an 80/20 stratified split with seed 42, checks that image IDs do
not overlap between training and validation, applies class weights, and uses
training-only random flip/rotation/zoom augmentation. The model is EfficientNetB0
with an ImageNet-pretrained frozen feature backbone, sparse categorical
cross-entropy, and Adam. Early stopping, learning-rate reduction, and best
validation-loss checkpointing are enabled.

Artifacts:

- `models\best_model.keras` — best validation-loss checkpoint.
- `outputs\split_manifest.json` — reproducible split IDs and grade counts.
- `outputs\evaluation_report.json` — measured metrics and per-class report.
- `outputs\training_history.csv` and `outputs\training_curves.png`.
- `outputs\confusion_matrix.png`.

The Kaggle `test.csv` has no diagnosis labels; evaluation metrics below are
therefore from the held-out validation split, not the unlabeled Kaggle test set.

### 3. Independent prediction and Grad-CAM checks

```powershell
$env:PYTHONPATH = "$PWD\src"
& '.\.venv\Scripts\python.exe' .\scripts\test_prediction.py --sample-count 5
& '.\.venv\Scripts\python.exe' .\scripts\test_gradcam.py --sample-count 3
```

The prediction script uses held-out validation IDs and reports the true grade
alongside the model output. The Grad-CAM script writes side-by-side PNG
comparisons to `outputs\gradcam\`.

### 4. Run the web application

```powershell
& '.\.venv\Scripts\python.exe' .\backend\app.py
```

Open `http://127.0.0.1:5000`. The Flask app loads and caches the trained model
at startup, serves the frontend and static assets, accepts PNG/JPEG uploads up
to 16 MiB, and deletes its temporary upload after processing.

API endpoints:

- `GET /api/health` — reports whether the model loaded.
- `POST /api/predict` — multipart form field `image`; returns the predicted
  grade, stage name, confidence, all five grade-indexed probabilities, and a
  base64-encoded side-by-side Grad-CAM PNG. It also returns
  `report_pdf_base64` and `report_filename`; the results page enables
  **Download full report** after a successful prediction. The PDF includes the
  prediction, all five probabilities, the Grad-CAM comparison, measured
  training/validation metrics, the per-grade classification report, confusion
  matrix, and medical disclaimer.

### 5. Integration and regression checks

```powershell
$env:PYTHONPATH = "$PWD\src"
& '.\.venv\Scripts\python.exe' .\scripts\test_system.py --sample-count 3
& '.\.venv\Scripts\python.exe' -m unittest discover -s .\tests -v
```

The system test compares the API's grade, stage, and full probability
distribution with the independent predictor for held-out images, and verifies
that the returned Grad-CAM artifact is a readable PNG and the report payload
is a PDF. To create a clearly marked example report from a held-out APTOS
validation image:

```powershell
& '.\.venv\Scripts\python.exe' .\scripts\generate_sample_report.py
```

The generated `outputs\sample_screening_report.pdf` is a project demonstration,
not a patient report.

## Preprocessing and class-order contract

`src\dr_app\preprocessing.py` is the shared image pipeline used by training,
inference, and Grad-CAM:

1. Decode and convert to RGB.
2. Resize to 224×224 while preserving aspect ratio with black padding.
3. Return `float32` pixels in `[0, 1]`.
4. The saved EfficientNet model applies its own expected input rescaling.

`src\dr_app\labels.py` is the single source of truth for grade indices. The
prediction module returns an ordered list with explicit `grade`, `stage_name`,
and `probability` fields, and the frontend validates that order before
displaying it.

## Measured training results

These are the results from the actual run stored in `outputs\evaluation_report.json`;
they are not performance guarantees:

- Training set: 2,929 images; validation set: 733 images.
- Best checkpoint: epoch 9; early stopping ended training after 14 epochs.
- Training accuracy/loss: **0.7767 / 0.5935**.
- Validation accuracy/loss: **0.7176 / 0.6983**.
- Quadratic weighted kappa: **0.8086**.

| Grade | Validation support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 — No DR | 361 | 0.9505 | 0.9584 | 0.9545 |
| 1 — Mild DR | 74 | 0.3750 | 0.6081 | 0.4639 |
| 2 — Moderate DR | 200 | 0.7438 | 0.4500 | 0.5607 |
| 3 — Severe DR | 39 | 0.3333 | 0.5385 | 0.4118 |
| 4 — Proliferative DR | 59 | 0.3692 | 0.4068 | 0.3871 |

Recall and F1 are substantially weaker for several disease grades, and the
validation split is relatively small for the rarest grades. This project needs
more representative data, external validation, and qualified clinical review
before any real-world use.

## Project structure

```text
Hack\
├── backend\app.py
├── frontend\
│   ├── index.html
│   ├── style.css
│   └── script.js
├── models\best_model.keras
├── outputs\
├── scripts\
│   ├── dataset_eda.py
│   ├── generate_sample_report.py
│   ├── test_gradcam.py
│   ├── test_prediction.py
│   └── test_system.py
├── src\dr_app\
│   ├── api.py
│   ├── gradcam.py
│   ├── labels.py
│   ├── model_loader.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── screening_report.py
│   └── train.py
├── tests\
├── requirements.txt
└── README.md
```
