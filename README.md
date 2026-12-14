# CV-034 · Breast-Ultrasound Texture Analysis with LBP

- **Student:** Karrar Haider Hussein Mohammed Al-Azzawi (كرار حيدر حسين محمد العزاوي)
- **Study Mode:** Morning Study (الدراسة الصباحية)
- **Course:** COM404 Computer Vision · Al-Farabi University (Academic Year 2026–2027)
- **Lecturer:** Dr. Almuntadher Mahmood
- **Project Code:** `CV-034` (Medical Imaging · Lectures L7, L10, L11, and L13)
---

## Problem

Radiologists screening breast ultrasound scans must separate malignant tumours from benign lesions or normal tissue despite ultrasound speckle noise and variable contrast. This project distinguishes benign/normal from malignant `128 × 128` ultrasound scans using rotation-invariant uniform Local Binary Patterns (`LBP riu2`) across three radii with a probability-calibrated SVM, compared against single-scale LBP, $\chi^2$ $k$-NN, and a small CNN trained from scratch.

---

## Data & Source

- **Dataset:** BreastMNIST (from MedMNIST v2 / MedMNIST+, derived from BUSI)
- **Official Site:** https://medmnist.com/
- **Direct 128 × 128 Archive:** https://zenodo.org/records/10519652/files/breastmnist_128.npz?download=1 (`MD5: 363e4b3f8d712e9b5de15470a2aaadf1`)
- **Size & Official Split:** **780** grayscale `128 × 128` (`uint8`) images partitioned into **546** train (`147` malignant / `399` benign-normal, `26.9%` malignant), **78** validation (`21` / `57`), and **156** test (`42` / `114`).
- **Clinical Label Remapping:** Raw MedMNIST stores `0 = malignant` and `1 = normal, benign`. We remap via `y = (y_raw == 0).astype(int)` so **`y = 1` is Malignant** (positive screening target) and **`y = 0` is Benign/Normal** (negative class). Thus Sensitivity = malignant recall and Specificity = benign/normal recall.
- **Data Hygiene Audit:** Exact MD5 hash checking (`src/prepare_data.py`) confirmed 0 train–val duplicates, 0 val–test duplicates, and 1 exact duplicate image hash shared between official train and test splits (kept unaltered to respect the official split and disclosed as a limitation).

---

## Prepare the data

From the repository root with Python 3.12 installed, run the following commands.

```bash
python -m pip install numpy matplotlib
python data/download_data.py
python src/prepare_data.py
```

The script verifies the dataset checksum, remaps the labels and writes [the split audit](results/dataset_summary.json). The raw archive stays local. The full dependencies for training and evaluation appear in `requirements.txt`.

![Training examples from both classes](results/sample_images.png)

## Citations & AI Assistance Disclosure

- **MedMNIST v2 Dataset:** Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. (2023). *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data, 10(1), 41. https://medmnist.com/
- **Original BUSI Source:** Al-Dhabyani, W., Gomaa, M., Khaled, H., & Fahmy, A. (2020). *Dataset of breast ultrasound images.* Data in Brief, 28, 104863.
- **LBP Method:** Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). *Multiresolution gray-scale and rotation invariant texture classification with local binary patterns.* IEEE TPAMI, 24(7), 971–987.
- **Software Libraries:** NumPy, SciPy, Pillow, Matplotlib, scikit-learn (Pedregosa et al., 2011), PyTorch (Paszke et al., 2019), ReportLab, pytest.
- **AI Assistant Disclosure:** In accordance with COM404 integrity guidelines, an AI coding assistant was used to help design, modularize, test, and document the codebase and draft the two-page report. Google Antigravity (Gemini) assisted with implementation and report preparation. ChatGPT assisted with review, selected tests, documentation and packaging.
