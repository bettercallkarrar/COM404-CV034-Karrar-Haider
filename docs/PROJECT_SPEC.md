# Project Specification — CV-034: Breast-Ultrasound Texture Analysis with LBP

## 1. Assignment Identification

- **Course:** COM404 Computer Vision (4th Stage, Semester 7, Academic Year 2026–2027)
- **Lecturer:** Dr. Almuntadher Mahmood, Al-Farabi University
- **Student:** Karrar Haider Hussein Mohammed Al-Azzawi (كرار حيدر حسين محمد العزاوي) — Morning Study (الدراسة الصباحية)
- **Project Code & Title:** `CV-034` — *Breast-ultrasound texture analysis with LBP* (Medical imaging)
- **Assigned Lectures:** L7 (Local Binary Patterns), L10 (ML Evaluation, Splits, ROC/AUC), L11 (SVM & k-NN), supplemented by L13 (Small CNN)

## 2. Reconciled Requirements Hierarchy

1. **Problem:** Distinguish benign/normal from malignant breast ultrasound images using texture (`Screenshot 2026-12-14 005131.pdf` & `COM404 Projects_2026-2027.pdf` p. 19).
2. **Data & Source:** BreastMNIST (MedMNIST v2+, `https://medmnist.com/`), official `train` / `val` / `test` split, `128 × 128` resolution (`breastmnist_128.npz`).
3. **Required Methods (`CV-034` brief):**
   - `LBP riu2` histograms at three radii.
   - SVM with probability output.
   - Compare with a small CNN (trained from scratch on the same official split).
4. **Required Reported Results (`CV-034` brief):**
   - ROC curves and AUC of both models.
   - Confusion matrices.
   - Sensitivity and specificity at the chosen threshold.
5. **Repository & Report Deliverables (`COM404 Projects_2026-2027.pdf` pp. 2–4):**
   - Public GitHub repository containing complete runnable code, `requirements.txt`, `data/` download script only (never upload datasets or model files > 50 MB), `src/` (`prepare_data.py`, `features.py`, `model.py`, `train.py`, `evaluate.py`), `results/` (figures & tables), `README.md`, and `report/report.pdf`.
   - Two-page PDF report (`report/report.pdf`, A4, 11 pt, max 2 pages, no introduction/literature review, strictly Problem, Data, Method, Results, Analysis, Limits & Next Step).
   - Commits on at least 4 different days; fixed random seeds; explicit citations for dataset, libraries, and AI assistant usage.

## 3. Method choices

The brief explicitly asks for a CNN comparison alongside Lectures 7, 10 and 11. Lecture 13 supports that comparison. Keep the official split and disclose the identical image shared by training and testing. Interpret the results as a course benchmark.

## 4. Evaluation protocol

- Hyperparameter tuning (`C`, `gamma`, `kernel`, `k`) uses **5-fold Stratified CV on the 546 training images only**.
- The average of training CV AUC and validation AUC selects the LBP representation. The CNN uses training-only normalisation statistics and validation AUC for early stopping.
- Operating thresholds ($\tau_J^*$ via Youden's $J$ and $\tau_{\text{screen}}$) are selected on the **validation set only** before single-pass evaluation on the **156 held-out test images**.
- No synthetic data is ever substituted for experimental evaluation; synthetic patches are used strictly in unit tests (`tests/test_pipeline.py`).
