# Netra AI: AI-Based Diabetic Retinopathy Screening Prototype

## Cover Page

- **Project title:** Netra AI — Explainable Diabetic Retinopathy Screening Prototype
- **Project type:** Computer Vision and Image Processing Project
- **Dataset:** APTOS 2019 Blindness Detection
- **Model:** EfficientNetB0 transfer learning
- **Technology:** TensorFlow/Keras, Python, Flask, HTML, CSS, JavaScript
- **Prepared for:** [Institution Name]
- **Submitted by:** [Student Name(s)]
- **Roll number / ID:** [Roll Number(s)]
- **Guide name:** [Guide Name]
- **Academic year:** [Academic Year]
- **Submission date:** [Submission Date]

---

## 1. Abstract

Netra AI is a research-oriented web application that analyzes a retinal fundus
image and estimates the severity of diabetic retinopathy (DR). The system uses
an EfficientNetB0 convolutional neural network trained with APTOS 2019 data to
classify an image into one of five disease grades: No DR, Mild DR, Moderate DR,
Severe DR, or Proliferative DR.

The project also uses Grad-CAM to create a visual explanation for the predicted
grade. The application provides the predicted stage, model confidence, five
grade probabilities, a Grad-CAM image, and a downloadable PDF report. The final
prototype includes a Flask backend, a browser-based frontend, shared
preprocessing and prediction modules, a saved Keras model, data and model
evaluation artifacts, and unit and integration test scripts.

The measured held-out validation accuracy was **71.76%**, and the quadratic
weighted kappa was **0.8086**. These results show useful agreement and strong
performance for the No DR class, but weaker recall and precision for several
moderate and severe disease grades. Therefore, this is an educational research
prototype and not a clinically validated diagnostic system.

---

## 2. Problem Statement

Diabetic retinopathy is a complication of diabetes that can damage blood vessels
in the retina. Screening large numbers of fundus images manually requires
qualified eye-care professionals and can be time-consuming. The project aims to
develop an automated image-classification prototype that:

- accepts a retinal fundus image;
- identifies one of five DR severity grades;
- reports probabilities for all five grades;
- visually indicates regions that influenced the prediction; and
- provides the result in a downloadable report.

The system is intended to demonstrate computer vision, transfer learning,
explainable AI, backend deployment, and full-stack integration. It must not be
used for diagnosis, triage, or treatment decisions.

---

## 3. Objectives

1. Inspect and analyze the APTOS retinal dataset.
2. Preprocess fundus images consistently for training and prediction.
3. Train a five-class diabetic-retinopathy classification model.
4. Address class imbalance using balanced class weights.
5. Measure accuracy, loss, precision, recall, F1-score, and weighted kappa.
6. Preserve a reproducible held-out validation split.
7. Explain predictions using Grad-CAM.
8. Develop a Flask API and browser interface.
9. Generate a PDF summary of the estimate and model metrics.
10. Validate preprocessing, API behavior, prediction output, and report generation.

---

## 4. Scope of the Project

### 4.1 Included

- Data validation and exploratory data analysis.
- PNG/JPEG fundus image preprocessing.
- EfficientNetB0 transfer learning.
- 80/20 stratified training and validation split.
- Training callbacks and best-checkpoint selection.
- Class-weighted training.
- Quantitative evaluation and confusion-matrix analysis.
- Grad-CAM explanation generation.
- Flask REST API.
- Responsive web interface.
- Downloadable PDF screening report.
- Unit tests and integration-test scripts.
- Medical-safety limitations and disclaimers.

### 4.2 Not Included

- Clinical validation.
- Patient diagnosis or treatment recommendations.
- Medical approval or regulatory certification.
- Real-time hospital integration.
- Optical character recognition or patient record integration.
- Longitudinal disease tracking.
- External validation on an independent clinical dataset.

---

## 5. Dataset

The project uses the **APTOS 2019 Blindness Detection** training dataset.
`train.csv` contains the image ID and diagnosis grade for each image.

| Grade | Stage | Meaning |
|---:|---|---|
| 0 | No DR | No signs of diabetic retinopathy |
| 1 | Mild DR | Mild stage |
| 2 | Moderate DR | Moderate stage |
| 3 | Severe DR | Severe stage |
| 4 | Proliferative DR | Most advanced stage |

### 5.1 Dataset Validation

The recorded dataset report contains:

- 3,662 training CSV records;
- 3,662 matched training images;
- 0 duplicate IDs;
- 0 missing images;
- 0 unmatched images;
- 0 invalid labels;
- 0 unreadable images;
- approximately 8.60 GB of image data.

### 5.2 Original Class Distribution

| Grade | Number of Images | Percentage of Dataset |
|---:|---:|---:|
| 0 — No DR | 1,805 | 49.29% |
| 1 — Mild DR | 370 | 10.10% |
| 2 — Moderate DR | 999 | 27.28% |
| 3 — Severe DR | 193 | 5.27% |
| 4 — Proliferative DR | 295 | 8.05% |
| **Total** | **3,662** | **100.00%** |

The data is highly imbalanced. Grade 0 represents nearly half of the dataset,
while grades 3 and 4 have substantially fewer examples. This is an important
limitation because the model could otherwise learn to favor common classes.

### 5.3 Image Dimensions

The original APTOS images were stored at many resolutions. The major dimensions
included:

- 1050 × 1050: 974 images;
- 2416 × 1736: 638 images;
- 2588 × 1958: 533 images;
- 2048 × 1536: 351 images;
- 819 × 614: 287 images;
- 3216 × 2136: 410 images;
- 3388 × 2588: 141 images.

Because source resolutions differ, preprocessing resizes every image to a
consistent 224 × 224 shape before model input.

---

## 6. Development Methodology

The project was implemented in five main phases:

### Phase 1: Dataset Preparation

- examined the CSV structure and image folder;
- verified required columns;
- validated grade values from 0 through 4;
- detected duplicate IDs and missing or unmatched images;
- checked image readability;
- generated class-distribution and dimension visualizations.

### Phase 2: Model Development

- divided the data using an 80/20 stratified split;
- used random seed 42 for reproducibility;
- verified that no image ID appeared in both subsets;
- applied balanced class weights;
- implemented training-only random augmentation;
- used transfer learning from EfficientNetB0 pretrained on ImageNet;
- froze the EfficientNetB0 feature backbone;
- added global pooling, dropout, and a five-class dense output layer.

### Phase 3: Model Evaluation

- evaluated the best validation-loss checkpoint;
- calculated accuracy and loss;
- produced a confusion matrix;
- calculated precision, recall, F1-score, and support for every grade;
- calculated quadratic weighted kappa;
- saved training history and evaluation reports.

### Phase 4: Explainability and Reporting

- implemented Grad-CAM using the EfficientNetB0 `top_conv` layer;
- generated side-by-side original and heatmap overlay images;
- added a PDF report containing prediction probabilities and validation context;
- included an explicit medical disclaimer.

### Phase 5: Web Integration and Testing

- implemented Flask API endpoints;
- created the upload interface;
- added PNG/JPEG validation and a 16 MiB upload limit;
- generated JSON predictions and Base64 artifacts;
- implemented unit tests and system-test scripts;
- documented setup and execution commands.

---

## 7. Data Split

The split used:

- `validation_fraction = 0.20`;
- random seed `42`;
- stratified sampling;
- 2,929 training images;
- 733 validation images;
- no overlap between training and validation image IDs.

| Grade | Training Images | Validation Images |
|---:|---:|---:|
| 0 — No DR | 1,444 | 361 |
| 1 — Mild DR | 296 | 74 |
| 2 — Moderate DR | 799 | 200 |
| 3 — Severe DR | 154 | 39 |
| 4 — Proliferative DR | 236 | 59 |
| **Total** | **2,929** | **733** |

The Kaggle APTOS test CSV is unlabeled, so the project uses its held-out
validation split for reported model metrics. These metrics do not represent
performance on unseen clinical patients.

---

## 8. Image Preprocessing

The shared preprocessing pipeline is used by training, inference, Grad-CAM, and
tests.

1. Open the image with Pillow.
2. Convert the image to RGB.
3. Resize to 224 × 224 with aspect ratio preserved.
4. Pad empty space with black pixels.
5. Convert pixels to `float32`.
6. Scale pixel values to the range 0–1.
7. Add a batch dimension during prediction.
8. Apply EfficientNet's 0–255 rescaling inside the model.

Training-only augmentation is also applied through:

- random horizontal flips;
- random rotations up to approximately 5%;
- random zoom up to approximately 8%.

Only training images receive augmentation. Validation and uploaded images follow
the shared deterministic preprocessing pipeline.

---

## 9. Model Architecture

### 9.1 Selected Model

The project uses **EfficientNetB0** with pretrained **ImageNet** weights.
The EfficientNet backbone is frozen, so the downloaded pretrained convolutional
features are not retrained in this run.

### 9.2 Custom Classification Head

| Component | Description |
|---|---|
| Input | 224 × 224 × 3 RGB image |
| Augmentation | Horizontal flip, rotation, zoom |
| Rescaling | 0–255 pixel conversion |
| Backbone | EfficientNetB0 without top classifier |
| Feature pooling | Global average pooling |
| Regularization | Dropout at 0.30 |
| Output | Dense layer with 5 softmax units |
| Loss | Sparse categorical cross-entropy |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Batch size | 16 |
| Maximum epochs | 15 |

The softmax output contains one probability for each canonical grade. The grade
with the highest probability is selected as the prediction.

---

## 10. Training Configuration

The actual training run used:

- TensorFlow: 2.15.1;
- Python: 3.11;
- 15 configured epochs;
- batch size 16;
- stratified 80/20 split;
- random seed 42;
- Adam learning rate 0.001;
- balanced class weights;
- random horizontal flip, rotation, and zoom augmentation;
- model checkpoint monitoring validation loss;
- early stopping with patience 5;
- learning-rate reduction with patience 2;
- minimum learning rate 1 × 10⁻⁶;
- CPU execution because the verified TensorFlow installation did not expose a
  GPU.

### 10.1 Training Callbacks

- **ModelCheckpoint:** saves the lowest validation-loss model.
- **EarlyStopping:** stops if validation loss does not improve for five epochs.
- **RestoreBestWeights:** restores the best checkpoint weights.
- **ReduceLROnPlateau:** lowers the learning rate when validation loss plateaus.

The run completed 14 epochs and selected the **epoch 9** checkpoint.

---

## 11. Results

### 11.1 Overall Performance

| Metric | Training | Validation |
|---|---:|---:|
| Accuracy | 77.67% | 71.76% |
| Loss | 0.5935 | 0.6983 |
| Quadratic weighted kappa | — | 0.8086 |
| Evaluated samples | 2,929 | 733 |

The best checkpoint was selected by validation loss. In the validation set,
526 of 733 images were classified correctly.

### 11.2 Per-Class Validation Results

| Grade | Support | Precision | Recall | F1-Score |
|---:|---:|---:|---:|---:|
| 0 — No DR | 361 | 95.05% | 95.84% | 95.45% |
| 1 — Mild DR | 74 | 37.50% | 60.81% | 46.39% |
| 2 — Moderate DR | 200 | 74.38% | 45.00% | 56.07% |
| 3 — Severe DR | 39 | 33.33% | 53.85% | 41.18% |
| 4 — Proliferative DR | 59 | 36.92% | 40.68% | 38.71% |

The macro averages were:

- precision: 55.44%;
- recall: 59.24%;
- F1-score: 55.56%.

The weighted averages were:

- precision: 75.64%;
- recall: 71.76%;
- F1-score: 72.30%.

### 11.3 Confusion Matrix

| True \ Predicted | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| 0 — No DR | 346 | 13 | 2 | 0 | 0 |
| 1 — Mild DR | 11 | 45 | 13 | 1 | 4 |
| 2 — Moderate DR | 7 | 47 | 90 | 30 | 26 |
| 3 — Severe DR | 0 | 3 | 4 | 21 | 11 |
| 4 — Proliferative | 0 | 12 | 12 | 11 | 24 |

### 11.4 Result Interpretation

- Grade 0 had the strongest performance.
- Grade 1 was often confused with grades 0 and 2.
- Grade 2 was frequently confused with grades 1 and 3.
- Grade 3 had very limited support and moderate recall.
- Grade 4 was the weakest predicted class by F1-score.
- The quadratic weighted kappa of 0.8086 indicates strong ordinal agreement for
  this validation split, but it should not replace per-class analysis.

---

## 12. Explainable AI: Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) highlights regions that
contribute to the selected class score.

Implementation details:

- target convolution layer: `top_conv`;
- the predicted grade is explained by default;
- a class index can also be supplied for a specific grade;
- gradients are used to calculate channel importance;
- feature maps are weighted and passed through ReLU;
- the resulting map is normalized and resized to 224 × 224;
- the final output uses a 40% heatmap and 60% original image;
- the overlay is rendered as a side-by-side comparison.

Grad-CAM is an interpretability aid, not clinical evidence. It does not prove
which anatomical lesion caused the prediction and can highlight misleading
regions.

---

## 13. System Architecture

```text
Browser Frontend
      |
      | multipart PNG/JPEG upload
      v
Flask API
      |
      | shared preprocessing
      v
EfficientNetB0 Keras Model
      |
      +--> Five-grade probabilities
      |
      +--> Grad-CAM generation
      |
      +--> PDF report generation
      |
      v
JSON response and downloadable report
```

---

## 14. Backend API

### 14.1 Health Endpoint

`GET /api/health`

Returns the API status and confirms whether the model loaded.

### 14.2 Prediction Endpoint

`POST /api/predict`

Request:

- multipart form field: `image`;
- supported formats: PNG and JPEG;
- maximum upload size: 16 MiB.

Response includes:

- predicted grade;
- stage name;
- confidence;
- probability for all five grades;
- Grad-CAM target layer;
- Base64 Grad-CAM PNG;
- Base64 PDF report;
- PDF filename;
- medical disclaimer.

Temporary uploads are deleted after processing.

---

## 15. Frontend Features

The browser interface provides:

- a fundus-image upload card;
- drag-and-drop support;
- image preview;
- PNG/JPEG and size guidance;
- loading and error status;
- predicted grade and stage;
- model confidence display;
- probability distribution for all grades;
- Grad-CAM side-by-side visualization;
- PDF report download;
- DR stage reference information;
- prominent educational and medical disclaimers.

---

## 16. PDF Report

The downloadable report contains:

- report title and generated timestamp;
- uploaded filename;
- predicted grade and stage;
- model confidence;
- all five probabilities;
- Grad-CAM comparison;
- measured training and validation metrics;
- quadratic weighted kappa;
- per-grade classification report;
- confusion matrix;
- project and medical disclaimers.

The sample artifact is explicitly named `netra-ai-screening-report.pdf`.

---

## 17. Project Structure

```text
Hack/
├── backend/app.py
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
├── models/best_model.keras
├── outputs/
│   ├── evaluation_report.json
│   ├── dataset_report.json
│   ├── split_manifest.json
│   ├── training_history.csv
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── gradcam/
│   └── sample_screening_report.pdf
├── scripts/
│   ├── dataset_eda.py
│   ├── generate_sample_report.py
│   ├── test_prediction.py
│   ├── test_gradcam.py
│   └── test_system.py
├── src/dr_app/
│   ├── api.py
│   ├── gradcam.py
│   ├── labels.py
│   ├── model_loader.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── screening_report.py
│   └── train.py
├── tests/
├── requirements.txt
└── README.md
```

---

## 18. Software and Libraries

| Component | Technology |
|---|---|
| Programming language | Python 3.11 |
| Deep learning | TensorFlow 2.15.1 / Keras |
| Numerical processing | NumPy |
| Machine learning utilities | scikit-learn |
| Image processing | Pillow |
| Data visualization | Matplotlib |
| Backend web framework | Flask 3 |
| PDF generation | ReportLab |
| Frontend | HTML, CSS, JavaScript |
| Model format | `.keras` |

---

## 19. Testing

### 19.1 Unit Tests

The unit test suite contains 16 tests covering:

- frontend and static assets;
- API health and model loading;
- missing and invalid image uploads;
- upload size limits;
- canonical grade ordering;
- malformed probability output;
- image validation;
- RGB conversion and 224 × 224 preprocessing;
- PDF creation;
- report validation;
- stratified split behavior;
- no training/validation image ID overlap.

**Recorded verification:** all 16 tests passed on 11 December 2026.

### 19.2 Integration Testing

The `test_system.py` script compares independent prediction results with API
prediction results for held-out images. It checks:

- predicted grade;
- stage name;
- full probability distribution;
- Grad-CAM PNG validity;
- PDF report validity.

An attempted integration run was blocked because the sibling dataset directory
`D:\CVIP PROJECT\CVIP DATASET` was not present in the current environment.
This is an environment issue, not a failure in the Flask or unit-test code.

---

## 20. Setup and Execution Summary

```powershell
Set-Location "D:\CVIP PROJECT\Hack"
py -3.11 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r .\requirements.txt
$env:PYTHONPATH = "$PWD\src"
```

Dataset inspection:

```powershell
& ".\.venv\Scripts\python.exe" .\scripts\dataset_eda.py
```

Training:

```powershell
$env:PYTHONPATH = "$PWD\src"
& ".\.venv\Scripts\python.exe" -m dr_app.train
```

Prediction, Grad-CAM, and system checks:

```powershell
$env:PYTHONPATH = "$PWD\src"
& ".\.venv\Scripts\python.exe" .\scripts\test_prediction.py --sample-count 5
& ".\.venv\Scripts\python.exe" .\scripts\test_gradcam.py --sample-count 3
& ".\.venv\Scripts\python.exe" .\scripts\test_system.py --sample-count 3
```

Run the web application:

```powershell
& ".\.venv\Scripts\python.exe" .\backend\app.py
```

Open `http://127.0.0.1:5000`.

---

## 21. Limitations

1. The model is trained on a single public dataset.
2. The Kaggle test set is unlabeled, so no independent Kaggle test accuracy is
   available.
3. Rare grades have limited validation support.
4. The model does not distinguish image quality, scan artifacts, or invalid
   clinical conditions from DR classes.
5. Grad-CAM may highlight non-clinical or misleading regions.
6. The model was trained using CPU execution in the recorded environment.
7. No external, hospital, or demographic validation is included.
8. The 71.76% validation accuracy is not clinical sensitivity or specificity.
9. The system can produce a confident but incorrect output.
10. It has not undergone medical-device review or regulatory approval.

---

## 22. Future Scope

1. Test stronger transfer-learning backbones such as EfficientNetV2,
   ConvNeXt, or vision transformers.
2. Fine-tune selected EfficientNet backbone layers after an initial training
   stage.
3. Add optical quality assessment before classification.
4. Increase data for grades 1, 3, and 4.
5. Perform stratified k-fold cross-validation.
6. Add test-time augmentation and calibrated probabilities.
7. Improve class separation using focal loss or advanced sampling strategies.
8. Validate against external retina datasets and real clinical populations.
9. Calculate sensitivity, specificity, ROC-AUC, and confidence intervals.
10. Add clinician feedback and human-in-the-loop review.
11. Apply federated or privacy-preserving training for clinical deployment.
12. Conduct usability, security, and ethical reviews.

---

## 23. Conclusion

The Netra AI project successfully demonstrates an end-to-end diabetic-retinopathy
screening research pipeline. It includes dataset validation, preprocessing,
transfer-learning model development, class weighting, held-out evaluation,
Grad-CAM explanation, Flask deployment, a responsive web interface, PDF report
generation, and automated tests.

The trained EfficientNetB0 checkpoint achieved **71.76% validation accuracy**
and **0.8086 quadratic weighted kappa**. The model performed especially well for
No DR, but weaker for Mild, Severe, and Proliferative DR classes. These results
show that the project is technically functional, while also highlighting the
need for larger and more balanced data, external validation, and clinical
review before any real-world use.

---

## 24. Medical Disclaimer

Netra AI is a research and education prototype. It is not a medical device,
diagnostic service, or substitute for an ophthalmologist. Prediction confidence
does not represent diagnostic certainty. Grad-CAM highlights model influence
and is not definitive clinical evidence. Any retinal concern should be evaluated
by a qualified eye-care professional.
