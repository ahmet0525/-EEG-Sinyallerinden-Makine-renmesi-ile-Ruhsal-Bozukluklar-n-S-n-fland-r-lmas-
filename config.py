"""
Proje genel yapılandırması.
Tüm sabitler burada — değiştirmek için tek yer.
"""
from pathlib import Path

# Klasörler
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
MODELS = RESULTS / "models"

for p in [DATA_RAW, DATA_PROCESSED, FIGURES, TABLES, MODELS]:
    p.mkdir(parents=True, exist_ok=True)

# EEG ayarları
SFREQ_TARGET = 128          # Hz
FILTER_LOW = 0.5            # Hz
FILTER_HIGH = 45.0          # Hz
EPOCH_LENGTH = 2.0          # saniye
EPOCH_OVERLAP = 0.5         # %50

# Frekans bantları
BANDS = {
    "delta":     (1, 4),
    "theta":     (4, 8),
    "alpha":     (8, 12),
    "beta":      (12, 25),
    "high_beta": (25, 30),
    "gamma":     (30, 40),
}

# 19 kanal (10-20 sistemi)
CHANNELS_19 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "O2",
]

# Hemisferik çiftler (asimetri için)
HEMISPHERE_PAIRS = [
    ("Fp1", "Fp2"), ("F7", "F8"), ("F3", "F4"),
    ("T7", "T8"), ("C3", "C4"), ("P7", "P8"),
    ("P3", "P4"), ("O1", "O2"),
]

# Lob bazlı ROI kanal grupları
LOBES = {
    "frontal":   ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"],
    "temporal":  ["T7", "T8"],
    "parietal":  ["P7", "P3", "Pz", "P4", "P8"],
    "occipital": ["O1", "O2"],
    "central":   ["C3", "Cz", "C4"],
}

# Rastgelelik
RANDOM_SEED = 42