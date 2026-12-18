# CV-034 · Breast-Ultrasound Texture Analysis with LBP

[![View the CV-034 report (PDF)](report/assets/report-badge.svg)](report/report.pdf)

- **Student:** Karrar Haider Hussein Mohammed Al-Azzawi (كرار حيدر حسين محمد العزاوي)
- **Study Mode:** Morning Study (الدراسة الصباحية)
- **Course:** COM404 Computer Vision · Al-Farabi University (Academic Year 2026–2027)
- **Lecturer:** Dr. Almuntadher Mahmood
- **Project Code:** `CV-034` (Medical Imaging · Lectures 7, 10 and 11, with Lecture 13 for the CNN comparison)
- **GitHub:** [COM404-CV034-Karrar-Haider](https://github.com/bettercallkarrar/COM404-CV034-Karrar-Haider)

---

## Problem

Can texture features distinguish malignant ultrasound images from benign or normal images on BreastMNIST? This project compares a calibrated support vector machine (SVM) using rotation-invariant uniform local binary patterns (LBP) with a small convolutional neural network (CNN) trained from scratch.

On the 156 test images, the grid-based SVM missed **10 of 42** malignant cases and the CNN missed **13 of 42**. The CNN produced fewer false positives (14 versus 18). These results describe an educational benchmark and do not establish clinical performance.

---

## Data & Source

- **Dataset:** BreastMNIST (from MedMNIST v2 / MedMNIST+, derived from BUSI)
- **Official Site:** https://medmnist.com/
- **Direct 128 × 128 Archive:** https://zenodo.org/records/10519652/files/breastmnist_128.npz?download=1 (`MD5: 363e4b3f8d712e9b5de15470a2aaadf1`)
- **Size & Official Split:** **780** grayscale `128 × 128` (`uint8`) images partitioned into **546** train (`147` malignant / `399` benign-normal, `26.9%` malignant), **78** validation (`21` / `57`), and **156** test (`42` / `114`).
- **Clinical Label Remapping:** Raw MedMNIST stores `0 = malignant` and `1 = normal, benign`. We remap via `y = (y_raw == 0).astype(int)` so **`y = 1` is Malignant** (positive screening target) and **`y = 0` is Benign/Normal** (negative class). Thus Sensitivity = malignant recall and Specificity = benign/normal recall.
- **Data Hygiene Audit:** Exact MD5 hash checking (`src/prepare_data.py`) confirmed 0 train–val duplicates, 0 val–test duplicates, and 1 exact duplicate image hash shared between official train and test splits (kept unaltered to respect the official split and disclosed as a limitation).

---

## How the main classifier works

The selected LBP settings are (neighbours, radius) = (8, 1), (16, 3) and (24, 5). Each spatial cell contributes 10 + 18 + 26 = 54 histogram bins. A 4 × 4 grid gives **864 features per image**. The local codes are rotation invariant, while the grid retains spatial information. A balanced RBF SVM (C = 10, gamma = scale) converts these features to scores with sigmoid probability calibration.

The training script uses five-fold cross-validation on training data to select SVM hyperparameters. It ranks the three-radius representations by the average of training CV AUC and validation AUC. The CNN uses validation AUC for early stopping. Test scores play no role in choosing thresholds.

## Project Structure

```text
COM404-CV034-Karrar-Haider/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── download_data.py        # Downloads breastmnist_128.npz and verifies MD5
│   └── README.md               # Dataset source & label convention
├── src/
│   ├── config.py               # Seed (42), paths, LBP scale presets, metadata
│   ├── prepare_data.py         # Official split loader, remapping, integrity audit, sample grid
│   ├── features.py             # Lecture 7 circular bilinear LBP riu2 + spatial grids + chi^2
│   ├── model.py                # Chi2KNNClassifier, SVM builders (Platt calibration), SmallCNN
│   ├── train.py                # Training-only CV + val ablation + SmallCNN training
│   ├── evaluate.py             # Val Youden-J thresholding + single-pass test evaluation & plots
│   └── generate_report.py      # Dynamic 2-page A4 (11 pt) PDF report generator
├── tests/
│   └── test_pipeline.py        # 13 unit & Lecture 7/10/13 mathematical verification tests
├── docs/
│   ├── PROJECT_SPEC.md
│   ├── COURSE_ALIGNMENT.md
│   ├── IMPLEMENTATION_PLAN.md
│   └── REQUIREMENTS_TRACEABILITY.md
├── results/                    # Metrics CSV/JSON and 300 DPI visualizations
└── report/
    ├── assets/                 # Al-Farabi emblem and local README badge
    └── report.pdf              # Strict 2-page A4 academic submission report
```

---

## How to Run (From a Fresh Clone)

Use Python 3.12 and Git. The commands below use Windows Command Prompt (cmd). On macOS or Linux, replace the activation line with `source .venv/bin/activate`. Use a separate clone for experiments because running the scripts updates local figures and tables.

### 1. Clone and install dependencies

```bat
git clone https://github.com/bettercallkarrar/COM404-CV034-Karrar-Haider.git
cd COM404-CV034-Karrar-Haider

python -m venv .venv
.venv\Scripts\activate.bat

# For a CPU installation
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### 2. Inspect the archived run

The report can be generated directly from the tracked tables and figures. This step does not require the trained weights or download the dataset.

```bash
python -m pytest -v tests/test_pipeline.py
python src/generate_report.py
```

### 3. Reproduce the experiment from scratch

```bash
python data/download_data.py
python src/prepare_data.py
python src/train.py
python src/evaluate.py
python src/generate_report.py
```

Run training before evaluation. Model files are generated locally in `models/`. The recorded CNN run stopped after 44 epochs. Timings and learned weights can differ across CPUs and package versions even with seed 42. For a fresh run, use a separate checkout to preserve the supplied results. Compare the new CSV and figures against this README and review the analysis before submitting a regenerated report. The supplied table describes the archived run.

**Reproduction check.** In a separate CPU run (Python 3.12, PyTorch 2.8.0+cpu, scikit-learn 1.8.0, seed 42), all four LBP classifiers reproduced the archived test AUCs to four decimal places. The retrained CNN reached a test AUC of 0.8490, compared with 0.8563 in the archived run. The report, figures and table below all refer to the same archived run.

## Results (Held-Out BreastMNIST Test Split, *n* = 156)

Thresholds $\tau^*$ were selected strictly on the validation set ($n = 78$) by maximizing Youden's $J = \text{Sensitivity} + \text{Specificity} - 1$ before single-pass test evaluation. Confidence intervals are 1,000-resample stratified bootstrap 95% intervals.

| Model | Val AUC | Test AUC (95% CI) | Chosen $\tau^*$ | Sensitivity | Specificity | Balanced Acc. | $F_1$ |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Single LBP `(8,1)` + SVM | 0.7686 | 0.8185 `[0.747, 0.887]` | 0.1797 | 0.8571 | 0.5965 | 0.7268 | 0.5806 |
| 3-Radius LBP + $\chi^2$ $k$-NN (`k=15`) | 0.8463 | 0.8394 `[0.772, 0.906]` | 0.2961 | 0.7381 | 0.7982 | 0.7682 | 0.6458 |
| 3-Radius LBP (Global) + SVM | 0.8404 | 0.8375 `[0.766, 0.907]` | 0.2292 | 0.7857 | 0.7018 | 0.7437 | 0.6055 |
| **3-Radius LBP (`4×4` Grid) + SVM** | **0.9482** | **0.8743** `[0.811, 0.931]` | **0.2546** | **0.7619** | **0.8421** | **0.8020** | **0.6957** |
| Small CNN (4 blocks, 60,706 params) | 0.9332 | 0.8563 `[0.776, 0.919]` | 0.7927 | 0.6905 | 0.8772 | 0.7838 | 0.6824 |

The archived [CSV](results/metrics_summary.csv) includes run times. LBP timings include test feature extraction and validation and test predictions, whereas CNN timing includes test preprocessing and prediction only. These are different workloads.

- **Confusion Matrix Counts `(TN, FP, FN, TP)` at $\tau^*$:**
  - **3-Radius LBP (`4×4` Grid) + SVM:** `TN = 96`, `FP = 18`, `FN = 10`, `TP = 32`
  - **Small CNN (4 blocks):** `TN = 100`, `FP = 14`, `FN = 13`, `TP = 29`
- **Default Threshold (`0.50`) vs Validation-Chosen Threshold ($\tau^*$):** Without validation thresholding, `0.50` drops 3-Radius LBP (Grid) + SVM sensitivity to `0.5476` (specificity `0.9386`) and drops class-weighted Small CNN specificity to `0.2982` (sensitivity `0.9762`). The three operating points are compared in [results/threshold_comparison.csv](results/threshold_comparison.csv).

![ROC Curves and Confusion Matrices](results/report_main_figure.png)

### Additional Generated Outputs

- [results/sample_images.png](results/sample_images.png) — Representative Malignant vs Benign/Normal training scans
- [results/lbp_visualization.png](results/lbp_visualization.png) — Multi-scale $\text{LBP}^{\text{riu2}}$ maps at `(8,1)`, `(16,2)`, `(24,3)` and class-mean histograms ($\chi^2 = 0.00581$)
- [results/roc_curves.png](results/roc_curves.png) — Full-size test ROC curves with 95% CIs
- [results/confusion_matrices.png](results/confusion_matrices.png) — Side-by-side confusion matrices
- [results/cnn_training_curves.png](results/cnn_training_curves.png) — Small CNN loss and ROC-AUC training history
- [results/threshold_tradeoff.png](results/threshold_tradeoff.png) — Sensitivity vs Specificity across threshold $\tau$
- [results/failure_cases.png](results/failure_cases.png) — Misclassified test examples (e.g., diffuse low-contrast malignant scan `test #7` and benign/normal scan with measurement marks `test #76`)
- [results/ablation_val_results.csv](results/ablation_val_results.csv) — Validation ablation across single-scale, 3-radius global, and spatial grids

---

## Course Alignment & Algorithms

- **Lecture 7 (Local Binary Patterns):** Circular sampling $\mathbf{x}_p = \mathbf{c} + R(\cos\frac{2\pi p}{P}, -\sin\frac{2\pi p}{P})$ with bilinear interpolation, circular transition count $U \le 2$, rotation-invariant uniform $\text{LBP}^{\text{riu2}}_{P,R}$ ($P+2$ bins), multi-scale concatenation, spatial block grids, and $\chi^2$ histogram distance (`src/features.py`).
- **Lecture 10 (ML Pipelines & Evaluation):** Official train/validation/test splits with the duplicate disclosed below, stratified 5-fold CV inside `train` only, ROC curves, AUC, confusion matrices, Sensitivity/Specificity under imbalance, and Youden-$J$ threshold calibration (`src/train.py`, `src/evaluate.py`).
- **Lecture 11 (Supervised ML):** $k$-NN with $\chi^2$ distance (`Chi2KNNClassifier`) and soft-margin RBF/Linear/$\chi^2$-kernel SVMs with Platt probability calibration (`CalibratedClassifierCV`).
- **Lecture 13 (Deep Learning):** Compact 4-block `SmallCNN` (`16→32→64→64` channels, `60,706` trainable parameters verified analytically in [results/cnn_architecture.csv](results/cnn_architecture.csv)), class-weighted cross-entropy loss, train-only augmentations, and early stopping on validation AUC.

For detailed derivations and traceability, see [docs/COURSE_ALIGNMENT.md](docs/COURSE_ALIGNMENT.md), [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md), [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md), [docs/REQUIREMENTS_TRACEABILITY.md](docs/REQUIREMENTS_TRACEABILITY.md).

---

## Limitations

1. BreastMNIST contains only 42 malignant test scans (yielding overlapping 95% AUC CIs) and has 1 exact duplicate image shared between official train and test splits.
2. Whole-image `128 × 128` ultrasound crops retain measurement caliper crosshairs (`+`) and text annotations (e.g., `test #76`), which introduce sharp non-biological edges that can mislead both LBP histograms and CNN filters.

---

## Citations & AI Assistance Disclosure

- **MedMNIST v2 Dataset:** Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. (2023). *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data, 10(1), 41. https://medmnist.com/
- **Original BUSI Source:** Al-Dhabyani, W., Gomaa, M., Khaled, H., & Fahmy, A. (2020). *Dataset of breast ultrasound images.* Data in Brief, 28, 104863.
- **LBP Method:** Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). *Multiresolution gray-scale and rotation invariant texture classification with local binary patterns.* IEEE TPAMI, 24(7), 971–987.
- **Software Libraries:** NumPy, SciPy, Pillow, Matplotlib, scikit-learn (Pedregosa et al., 2011), PyTorch (Paszke et al., 2019), ReportLab, pytest.
- **AI Assistant Disclosure:** Google Antigravity (Gemini) assisted with implementation and report preparation. ChatGPT assisted with review, tests, documentation, report layout and drafting, and packaging.
