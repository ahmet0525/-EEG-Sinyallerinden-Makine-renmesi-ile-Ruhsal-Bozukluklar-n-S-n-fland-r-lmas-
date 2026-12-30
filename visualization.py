"""
Görselleştirme: topografik haritalar, grup karşılaştırmaları.
"""
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from pathlib import Path
from . import config


def plot_topomap(epochs, band: str, title: str,
                 save_path: Path | None = None):
    """Belirli bir bant için ortalama topografik harita."""
    psd = epochs.compute_psd(
        method="welch", fmin=config.BANDS[band][0],
        fmax=config.BANDS[band][1], verbose=False
    )
    power = psd.get_data().mean(axis=0)  # kanal ortalaması
    fig, ax = plt.subplots(figsize=(5, 5))
    mne.viz.plot_topomap(
        power, epochs.info, axes=ax, show=False,
        cmap="RdYlBu_r", contours=6
    )
    ax.set_title(f"{title} - {band}")
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_group_comparison(subject_df: pd.DataFrame, feature: str,
                           save_path: Path | None = None):
    """Kutu grafiği ile grup karşılaştırması."""
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=subject_df, x="label", y=feature, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_title(feature)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig