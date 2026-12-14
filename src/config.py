"""Central configuration and reproducible constants for COM404 CV-034."""

from pathlib import Path

# Deterministic random seed used across NumPy, Python random, scikit-learn, and PyTorch
SEED: int = 42

# Project directory layout
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_NPZ_PATH: Path = DATA_DIR / "breastmnist_128.npz"
MODELS_DIR: Path = ROOT_DIR / "models"
RESULTS_DIR: Path = ROOT_DIR / "results"
REPORT_DIR: Path = ROOT_DIR / "report"

# Official BreastMNIST (MedMNIST v2+ 128x128) download metadata
BREASTMNIST_128_URL: str = (
    "https://zenodo.org/records/10519652/files/breastmnist_128.npz?download=1"
)
BREASTMNIST_128_MD5: str = "363e4b3f8d712e9b5de15470a2aaadf1"
IMAGE_SIZE: int = 128

# Clinical label convention:
# Raw BreastMNIST encodes 0 = malignant, 1 = normal/benign.
# We remap clinically to y = 1 (Malignant, positive class) and y = 0 (Benign/Normal, negative class).
RAW_LABEL_MEANINGS = {
    0: "malignant",
    1: "normal, benign",
}
CLASS_NAMES = {
    0: "Benign/Normal",
    1: "Malignant",
}

# Multi-scale LBP configurations aligned with Lecture 7 (Slide 29)
PRIMARY_LBP_SCALES = ((8, 1), (16, 2), (24, 3))
WIDER_LBP_SCALES = ((8, 1), (16, 3), (24, 5))
SINGLE_LBP_SCALES = ((8, 1),)
GRID_SIZES = ((1, 1), (2, 2), (4, 4))

# Student & repository metadata
STUDENT_NAME_EN: str = "Karrar Haider Hussein Mohammed Al-Azzawi"
STUDENT_NAME_AR: str = "كرار حيدر حسين محمد العزاوي"
STUDY_MODE: str = "Morning Study (الدراسة الصباحية)"
PROJECT_CODE: str = "CV-034"
PROJECT_TITLE: str = "Breast-ultrasound texture analysis with LBP"
COURSE_NAME: str = "COM404 Computer Vision"
LECTURER_NAME: str = "Dr. Almuntadher Mahmood"
UNIVERSITY_NAME: str = "Al-Farabi University"
