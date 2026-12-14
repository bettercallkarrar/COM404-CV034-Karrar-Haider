# Dataset — BreastMNIST (MedMNIST v2+, 128 × 128)

This folder intentionally stores **only the download script** (`download_data.py`), not the raw `.npz` dataset, in accordance with the COM404 course repository policy (`data/*.npz` is listed in `.gitignore`).

## Source & Download

- **Dataset Name:** BreastMNIST (from MedMNIST v2 / MedMNIST+)
- **Official Website:** https://medmnist.com/
- **Direct 128 × 128 Archive (Zenodo):** https://zenodo.org/records/10519652/files/breastmnist_128.npz?download=1
- **Expected File & Checksum:** `breastmnist_128.npz` (~10.45 MiB / 10,961,822 bytes), MD5 `363e4b3f8d712e9b5de15470a2aaadf1`
- **Underlying Clinical Source:** Breast Ultrasound Images Dataset (BUSI), Al-Dhabyani et al. (*Data in Brief*, 2020)

Run from the repository root:

```bash
python data/download_data.py
```

## Official Split & Clinical Label Mapping

BreastMNIST provides an official, fixed partition of **780 grayscale ultrasound images** (128 × 128 `uint8`):

| Split | Images | Raw Label `0` (`malignant`) | Raw Label `1` (`normal, benign`) |
| --- | ---: | ---: | ---: |
| Train | 546 | Positive (`y = 1`) | Negative (`y = 0`) |
| Validation | 78 | Positive (`y = 1`) | Negative (`y = 0`) |
| Test | 156 | Positive (`y = 1`) | Negative (`y = 0`) |
| **Total** | **780** | | |

> **Label Convention Note:** MedMNIST stores `0 = malignant` and `1 = normal/benign`. In `src/prepare_data.py`, we remap labels clinically via `y = (y_raw == 0).astype(np.int64)` so that **`1 = Malignant`** (the positive screening target) and **`0 = Benign/Normal`** (the negative class). Thus **Sensitivity** directly measures malignant detection rate (`TP / (TP + FN)`) and **Specificity** measures benign/normal true-negative rate (`TN / (TN + FP)`).

## Citations

- Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. (2023). *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data, 10(1), 41.
- Al-Dhabyani, W., Gomaa, M., Khaled, H., & Fahmy, A. (2020). *Dataset of breast ultrasound images.* Data in Brief, 28, 104863.
