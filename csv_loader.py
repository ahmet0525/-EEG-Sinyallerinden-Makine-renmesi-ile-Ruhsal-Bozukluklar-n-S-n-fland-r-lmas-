"""
CSV veri seti yükleyici: eeg_data.csv → temiz X, y, groups.
Bu veri seti hazır özellikler içerir (AB + COH), ham EEG değil.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from . import config


# Meta sütunlar (modele girmeyecek)
META_COLS = ["no.", "no", "sex", "age", "eeg.date",
             "education", "IQ", "main.disorder", "specific.disorder"]

# Sınıf etiketlerini kısalt (rapor ve görseller için)
LABEL_MAP = {
    "Mood disorder": "Mood",
    "Addictive disorder": "Addictive",
    "Trauma and stress related disorder": "Trauma_stress",
    "Schizophrenia": "Schizophrenia",
    "Anxiety disorder": "Anxiety",
    "Healthy control": "Healthy",
    "Obsessive compulsive disorder": "OCD",
}


def load_eeg_csv(csv_path: Path | None = None) -> pd.DataFrame:
    """CSV'yi yükle, etiketleri kısalt, meta sütunları düzenle."""
    if csv_path is None:
        # Varsayılan: proje kökündeki eeg_data.csv
        # kod/ klasörünün bir üstü = BİYOSİNYAL VERİLERİ... klasörü
        csv_path = config.ROOT.parent / "eeg_data.csv"

    df = pd.read_csv(csv_path)
    print(f"[CSV] Yüklendi: {df.shape[0]} kişi, {df.shape[1]} sütun")

    # Etiketleri kısalt
    df["label"] = df["main.disorder"].map(LABEL_MAP)
    if df["label"].isna().any():
        bilinmeyen = df[df["label"].isna()]["main.disorder"].unique()
        print(f"[!] Tanınmayan etiketler: {bilinmeyen}")

    # subject_id olarak 'no.' sütununu kullan
    df["subject_id"] = df["no."].astype(str)

    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Özellik sütunları: META + label + subject_id + Unnamed hariç hepsi."""
    exclude = set(META_COLS) | {"label", "subject_id"}
    return [c for c in df.columns
            if c not in exclude
            and c.strip() not in exclude
            and not c.startswith("Unnamed")]


def get_ab_columns(df: pd.DataFrame) -> list:
    """Sadece AB (Absolute Power) sütunları."""
    return [c for c in df.columns if c.startswith("AB.")]


def get_coh_columns(df: pd.DataFrame) -> list:
    """Sadece COH (Coherence) sütunları."""
    return [c for c in df.columns if c.startswith("COH.")]


def clean_features(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Eksik değerleri temizle: medyan ile doldur, sonsuzları at."""
    X = df[feature_cols].copy()
    # Sonsuz değerleri NaN'a çevir
    X = X.replace([np.inf, -np.inf], np.nan)
    # Eksik değerleri sütun medyanı ile doldur
    n_missing = int(X.isna().sum().sum())
    if n_missing > 0:
        print(f"[CSV] {n_missing} eksik değer medyan ile dolduruldu")
        X = X.fillna(X.median())
    return X