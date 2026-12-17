# Implementation Architecture & Design Decisions — CV-034

## 1. Repository Layout

```text
COM404-CV034-Karrar-Haider/
├── .gitignore                   # Excludes raw .npz data and trained model binaries (>50 MB rule)
├── README.md                    # Complete overview, exact run commands, metrics table, and report link
├── requirements.txt             # Reproducible Python dependencies
├── data/
│   ├── download_data.py         # Atomic Zenodo downloader + MD5 checksum verification
│   └── README.md                # BreastMNIST source citation, split details, and label mapping
├── src/
│   ├── __init__.py
│   ├── config.py                # Seed (42), paths, LBP scale sets, metadata constants
│   ├── prepare_data.py          # Loader, clinical remapping, integrity/duplicate audit, sample grid
│   ├── features.py              # Pure NumPy Lecture 7 LBP riu2 + spatial grids + chi^2 distance
│   ├── model.py                 # Chi2KNNClassifier, Chi2KernelSVM, SVM pipeline, SmallCNN
│   ├── train.py                 # Training-only CV tuning, ablation study, and SmallCNN training
│   ├── evaluate.py              # Validation threshold selection, single-pass test evaluation & plots
│   └── generate_report.py       # Dynamic 2-page A4 11 pt academic PDF builder
├── tests/
│   └── test_pipeline.py         # Unit & mathematical tests (Lecture 7 worked examples, CNN parameters, thresholds)
├── docs/
│   ├── PROJECT_SPEC.md
│   ├── IMPLEMENTATION_PLAN.md
│   ├── REQUIREMENTS_TRACEABILITY.md
│   └── COURSE_ALIGNMENT.md
├── results/                     # Generated CSV/JSON metrics and 300 DPI figures
└── report/
    └── report.pdf               # Two-page A4 academic submission report
```

## 2. End-to-End Data & Leakage-Control Pipeline

```text
breastmnist_128.npz (780 × 128 × 128 uint8)
  │  Clinical remapping: y = 1 (Malignant, raw 0), y = 0 (Benign/Normal, raw 1)
  ├──► Train (546) ──► 5-fold Stratified CV (SVM C, gamma, kernel; k-NN k, weights)
  │                 ──► Train-only mean/std & augmentations for SmallCNN
  ├──► Val   (78)  ──► LBP scale/grid selection & SmallCNN early stopping
  │                 ──► Operating threshold selection (Youden-J τ* & ≥90% Sens τ_screen)
  └──► Test  (156) ──► Single-pass ROC/AUC (95% bootstrap CI), Confusion Matrices, Sensitivity/Specificity
```

## 3. Key Engineering Choices

1. **Exact Lecture 7 Vectorized LBP Implementation (`src/features.py`):**
   Rather than treating LBP as an opaque external call, `compute_lbp_riu2_map` explicitly implements circular sampling $\mathbf{x}_p = \mathbf{c} + R(\cos\frac{2\pi p}{P}, -\sin\frac{2\pi p}{P})$, bilinear interpolation, equality-safe flat-region thresholding ($g_p - g_c \ge -\epsilon$), uniformity $U \le 2$, and $\text{riu2}$ mapping. Only interior pixels `[ceil(R) : H - ceil(R), ceil(R) : W - ceil(R)]` are evaluated so zero-padding never manufactures artificial border edges.
2. **Consistent Probability Outputs & Class Imbalance Handling (`src/model.py`, `src/train.py`):**
   - BreastMNIST has ~26.9% malignant scans (imbalanced). Both `SVC(..., class_weight="balanced") with CalibratedClassifierCV` and `SmallCNN` (`CrossEntropyLoss(weight=inverse_freq)`) compensate for imbalance during training.
   - Because SVM decision thresholds shift under probability calibration, threshold $\tau^*$ is chosen explicitly on the validation ROC curve via Youden's $J$ rather than blindly assuming $\tau = 0.50$.
3. **Lightweight CPU-Friendly CNN (`SmallCNN`):**
   A 4-block convolutional network (16→32→64→64 channels, 60,706 trainable parameters) with BatchNorm, ReLU, $2\times 2$ MaxPool, global average pooling, and Dropout (0.3) limits the parameter count and helps control overfitting with $N = 546$ training scans.
4. **Dynamic Report Synchronization (`src/generate_report.py`):**
   The metrics table entries in `report/report.pdf` are populated programmatically from `results/metrics_summary.json`, `results/dataset_summary.json`, `results/cnn_architecture.csv`, and `results/failure_cases.csv`, preventing transcription mismatches between repository outputs and the submitted PDF.
