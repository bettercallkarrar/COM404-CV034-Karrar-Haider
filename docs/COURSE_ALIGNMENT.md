# Course Alignment — COM404 Lectures to Project CV-034

This document maps every mathematical definition, algorithm, and evaluation rule in `COM404-CV034-Karrar-Haider` directly to the supplied course materials (`COM404 Computer Vision Course Notes.pdf` and lecture slides `Lectures 5-9.pptx` / `Lectures 10-15.pptx`).

## 1. Lecture 7 — Local Binary Patterns (LBP)

*Reference: Course Notes pp. 63–70; `Lectures 5-9.pptx` Slides 26–36.*

1. **Circular Neighbourhood & Bilinear Interpolation (Sec. 7.2, p. 65; Slide 29):**
   Around centre $\mathbf{c} = (x, y)$ (column $x$ right, row $y$ downward), $P$ samples on a circle of radius $R$ sit at:
   $$\mathbf{x}_p = \mathbf{c} + R\left(\cos\frac{2\pi p}{P},\; -\sin\frac{2\pi p}{P}\right), \quad p = 0, \dots, P - 1$$
   Off-grid positions are evaluated via bilinear interpolation from the four surrounding pixels:
   $$g = g_{00}(1-a)(1-b) + g_{10}a(1-b) + g_{01}(1-a)b + g_{11}ab$$
   Implemented verbatim in `src/features.py:compute_lbp_riu2_map`.

2. **Thresholding, Uniformity $U$, and $\text{LBP}_{P,R}^{\text{riu2}}$ (Sec. 7.1 & 7.3, pp. 63–67; Slides 27–31):**
   Each neighbour bit is $s_p = s(g_p - g_c) = 1$ if $g_p \ge g_c$ else $0$, so a strictly increasing transformation of the sampled intensities preserves their order (Slide 32). Nonlinear changes before interpolation and quantisation can affect comparisons. Circular transitions are:
   $$U = \sum_{p=0}^{P-1} |s_p - s_{(p+1)\bmod P}|, \qquad \text{LBP}_{P,R}^{\text{riu2}} = \begin{cases} \sum_{p=0}^{P-1} s_p & U \le 2 \\ P + 1 & \text{otherwise} \end{cases}$$
   yielding $P + 2$ histogram bins per scale: **10** bins for $P=8$, **18** bins for $P=16$, and **26** bins for $P=24$.

3. **Multi-Scale Concatenation & Spatial Grids (Sec. 7.2 & 7.4, pp. 65, 68; Slides 29, 34):**
   Slide 29 explicitly prescribes multi-scale LBP by concatenating histograms across three radii — $(8,1), (16,2), (24,3)$ ($10 + 18 + 26 = 54$ dimensions globally) — and Slide 34 introduces spatial block grids ($G_y \times G_x$) to preserve coarse lesion location when comparing histograms. The selected grid model uses the wider settings $(8,1), (16,3), (24,5)$ and a $4 \times 4$ grid, giving $54 \times 16 = 864$ dimensions. Both global $(1\times 1)$ and spatial $(2\times 2, 4\times 4)$ configurations are ablated on validation in `src/train.py`.

4. **Chi-Square Histogram Distance (Sec. 7.4, pp. 68–69; Slide 33):**
   $$\chi^2(\mathbf{h}, \mathbf{k}) = \sum_{i:\, h_i + k_i > 0} \frac{(h_i - k_i)^2}{h_i + k_i}$$
   Implemented in `src/features.py:chi_square_distance` (and verified against Question 7.5, p. 69) and used both in the $\chi^2$ $k$-NN baseline (`Chi2KNNClassifier`) and the exponential $\chi^2$ SVM kernel (`Chi2KernelSVM`).

## 2. Lecture 10 — Machine Learning Pipelines, Metrics & ROC Analysis

*Reference: Course Notes pp. 87–89; `Lectures 10-15.pptx` Slides 3–9.*

1. **Three Vision Pipelines (Sec. 10.1, p. 87; Slide 4):**
   Project `CV-034` directly compares Pipeline 2 (*hand-crafted LBP texture features + learned SVM classifier*) against Pipeline 3 (*end-to-end Small CNN trained from raw pixels*).
2. **Official Splits & Cross-Validation (Sec. 10.1, p. 87; Slide 5):**
   Official Train (546) / Validation (78) / Test (156) splits are strictly respected: 5-fold stratified CV on Train tunes SVM/k-NN hyperparameters; The mean of training CV AUC and validation AUC selects the LBP representation. Validation determines CNN early stopping and thresholds. One exact image is shared by the official training and test sets. Standardisation (`StandardScaler`, train mean/std for CNN) is fitted on Train only.
3. **Confusion Matrix, Sensitivity, Specificity, Precision, $F_1$ (Sec. 10.2, p. 87; Slide 6):**
   Because BreastMNIST is imbalanced (~27% malignant), accuracy alone is misleading; we report Sensitivity ($\text{TP}/(\text{TP}+\text{FN})$), Specificity ($\text{TN}/(\text{TN}+\text{FP})$), Balanced Accuracy, Precision, and $F_1$.
4. **Threshold Selection, ROC Curve & AUC (Sec. 10.3, p. 88; Slide 7):**
   Probability outputs allow sweeping thresholds $\tau$ to plot TPR vs FPR (ROC) and measure ranking quality (AUC). For this project we choose $\tau^*$ on validation via Youden's $J = \text{TPR} - \text{FPR}$ and also analyze a high-sensitivity ($\ge 90\%$ validation recall) screening threshold.

## 3. Lecture 11 — Supervised Machine Learning ($k$-NN & SVM)

*Reference: Course Notes pp. 90–92; `Lectures 10-15.pptx` Slides 10–16.*

1. **$k$-Nearest Neighbours (Sec. 11.1, p. 90; Slides 11–12):**
   `Chi2KNNClassifier` implements the Lecture 7 + 11 non-parametric baseline with odd $k$ tuned on training CV.
2. **Maximum-Margin SVM & Kernels (Sec. 11.2, p. 90; Slides 11, 13):**
   Solves $\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|^2 + C\sum_j \xi_j$ (soft margin $C$, with `class_weight="balanced"` for the ~27% malignant minority) and tests Linear, RBF, and $\chi^2$-RBF kernels with Platt probability calibration (`CalibratedClassifierCV(method="sigmoid", cv=5)`).

## 4. Lecture 13 — Deep Learning (Small CNN)

*Reference: Course Notes pp. 97–99; `Lectures 10-15.pptx` Slides 24–30.*

1. **CNN Architecture, Output Sizes & Parameter Counts (Sec. 13.1–13.2, pp. 97–98; Slides 25–28):**
   `SmallCNN` stacks 4 `Conv2d(3×3, S=1, P=1)` + `BatchNorm2d` + `ReLU` blocks with `MaxPool2d(2×2, S=2)` and global average pooling into a `Linear(64, 2)` softmax head. Output dimensions follow $N_{\text{out}} = \lfloor(N_{\text{in}} + 2P - K)/S\rfloor + 1$ and conv parameter counts follow $(K \cdot K \cdot C_{\text{in}} + 1) \cdot C_{\text{out}}$, audited explicitly in `results/cnn_architecture.csv`.
2. **Training & Overfitting Control (Sec. 13.3, p. 99; Slide 29):**
   Because $N_{\text{train}} = 546$ is small, `SmallCNN` uses class-weighted cross-entropy loss, Adam with L2 weight decay (`1e-4`), dropout (`0.3`), train-only data augmentation (horizontal flips, $\pm 10^\circ$ rotation, small translations, mild contrast jitter), and validation-AUC early stopping.
