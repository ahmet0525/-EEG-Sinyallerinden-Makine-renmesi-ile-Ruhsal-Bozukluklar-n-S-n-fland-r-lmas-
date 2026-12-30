"""
Kişi-bazlı özellik tablosu: bant güçleri + asimetri + ROI ortalamaları.
"""
import numpy as np
import pandas as pd
from . import config


def build_subject_features(epoch_features: pd.DataFrame) -> pd.DataFrame:
    """
    Epoch düzeyindeki bant güçlerini kişi bazlı ortalamaya çevirir,
    asimetri ve ROI özelliklerini ekler.
    """
    band_cols = [c for c in epoch_features.columns
                 if any(c.endswith("_" + b) for b in config.BANDS)]

    # Kişi bazlı ortalama
    subject_df = (epoch_features
                  .groupby(["subject_id", "label"])[band_cols]
                  .mean().reset_index())

    # Asimetri indeksi
    for sol, sag in config.HEMISPHERE_PAIRS:
        for band in config.BANDS:
            c_sol = f"{sol}_{band}"
            c_sag = f"{sag}_{band}"
            if c_sol in subject_df.columns and c_sag in subject_df.columns:
                subject_df[f"AI_{sol}_{sag}_{band}"] = (
                    (subject_df[c_sag] - subject_df[c_sol])
                    / (subject_df[c_sag] + subject_df[c_sol] + 1e-12)
                )

    # ROI ortalamaları
    for lobe, channels in config.LOBES.items():
        for band in config.BANDS:
            cols = [f"{ch}_{band}" for ch in channels
                    if f"{ch}_{band}" in subject_df.columns]
            if cols:
                subject_df[f"ROI_{lobe}_{band}"] = subject_df[cols].mean(axis=1)

    return subject_df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Model için kullanılacak özellik kolonları (metadata hariç)."""
    exclude = {"subject_id", "label"}
    return [c for c in df.columns if c not in exclude]