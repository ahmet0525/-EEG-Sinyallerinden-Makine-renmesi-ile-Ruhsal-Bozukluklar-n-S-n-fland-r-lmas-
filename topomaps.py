"""
Topografik haritalar: 19 kanal × 6 bant için grup ortalaması ve fark haritaları.
CSV'deki AB (Absolute Power) sütunlarından kanal-bant güçlerini çıkarır.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mne
from pathlib import Path
from . import config, csv_loader

# 19 kanalın 10-20 koordinatları (MNE standard_1020)
CHANNELS_19 = config.CHANNELS_19

# Sütun adı eşlemesi: CSV'deki kanal adları
# AB.A.delta.a.FP1 → FP1, delta
# AB.A.delta.b.FP2 → FP2, delta
# ... gibi. Kanal adını sütun adının sonundan alıyoruz.
CSV_CHANNEL_MAP = {
    "FP1": "Fp1", "FP2": "Fp2", "F7": "F7", "F3": "F3",
    "Fz": "Fz", "F4": "F4", "F8": "F8",
    "T3": "T7", "C3": "C3", "Cz": "Cz", "C4": "C4", "T4": "T8",
    "T5": "P7", "P3": "P3", "Pz": "Pz", "P4": "P4", "T6": "P8",
    "O1": "O1", "O2": "O2",
}

# Bant eşlemesi: CSV'deki bant adı → config.BANDS anahtarı
BAND_MAP = {
    "delta": "delta",
    "theta": "theta",
    "alpha": "alpha",
    "beta": "beta",
    "highbeta": "high_beta",
    "gamma": "gamma",
}


def extract_channel_band_matrix(df: pd.DataFrame, band: str,
                                  group_label: str | None = None):
    """
    Belirli bir bant için kanal × kişi matrisi çıkar.
    Bant harfini (A=delta, B=theta, ...) otomatik bulur.
    """
    if group_label is not None:
        df = df[df["label"] == group_label]

    # Bant harfini bul: AB.<HARF>.<bant>.*
    # Önce doğrudan dene: AB.A.delta.*
    prefix = f"AB.A.{band}."
    cols = [c for c in df.columns if c.startswith(prefix)]

    # Bulamadıysa, tüm AB.*.{band}.* sütunlarını ara
    if not cols:
        cols = [c for c in df.columns
                if c.startswith("AB.") and f".{band}." in c]

    if not cols:
        print(f"[!] {band} için hiç sütun bulunamadı")
        return np.array([]), []

    # Kanal adını çıkar (son parça)
    channel_cols = {}
    for c in cols:
        parts = c.split(".")
        if len(parts) >= 5:
            ch_raw = parts[-1]  # FP1, FP2, ...
            ch_mne = CSV_CHANNEL_MAP.get(ch_raw)
            if ch_mne:
                channel_cols[ch_mne] = c

    # 19 kanalın hepsi var mı?
    missing = [ch for ch in CHANNELS_19 if ch not in channel_cols]
    if missing:
        print(f"[!] Eksik kanallar ({band}): {missing}")

    # Matris oluştur
    ordered_cols = [channel_cols[ch] for ch in CHANNELS_19
                    if ch in channel_cols]
    ordered_channels = [ch for ch in CHANNELS_19 if ch in channel_cols]

    data = df[ordered_cols].values.T  # (n_channels, n_subjects)
    return data, ordered_channels


def make_info(channels: list) -> mne.Info:
    """19 kanal için MNE Info oluştur."""
    info = mne.create_info(ch_names=channels, sfreq=128,
                            ch_types="eeg")
    montage = mne.channels.make_standard_montage("standard_1020")
    info.set_montage(montage, on_missing="ignore")
    return info


def plot_group_topomap(df: pd.DataFrame, band: str,
                        group_label: str,
                        save_path: Path | None = None):
    """Tek grup için ortalama topografik harita."""
    data, channels = extract_channel_band_matrix(df, band, group_label)
    mean_power = data.mean(axis=1)

    info = make_info(channels)

    fig, ax = plt.subplots(figsize=(6, 5))
    im, _ = mne.viz.plot_topomap(
        mean_power, info, axes=ax, show=False,
        cmap="RdYlBu_r", contours=6,
        vlim=(np.percentile(mean_power, 2), np.percentile(mean_power, 98))
    )
    ax.set_title(f"{group_label} — {band}", fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_difference_topomap(df: pd.DataFrame, band: str,
                             disorder: str,
                             healthy: str = "Healthy",
                             save_path: Path | None = None):
    """
    Bozukluk − Sağlıklı fark haritası.
    Kırmızı = bozuklukta daha yüksek, mavi = bozuklukta daha düşük.
    """
    data_dis, channels = extract_channel_band_matrix(df, band, disorder)
    data_healthy, _ = extract_channel_band_matrix(df, band, healthy)

    diff = data_dis.mean(axis=1) - data_healthy.mean(axis=1)

    info = make_info(channels)

    vmax = np.abs(diff).max()
    fig, ax = plt.subplots(figsize=(6, 5))
    im, _ = mne.viz.plot_topomap(
        diff, info, axes=ax, show=False,
        cmap="RdBu_r", contours=6,
        vlim=(-vmax, vmax)
    )
    ax.set_title(f"{disorder} − Healthy — {band}\n"
                 f"(kırmızı: bozuklukta yüksek, mavi: düşük)",
                 fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_band_grid(df: pd.DataFrame, disorder: str,
                    healthy: str = "Healthy",
                    save_path: Path | None = None):
    """
    6 bant × 2 satır (bozukluk vs fark) = 12 harita tek figürde.
    """
    bands = ["delta", "theta", "alpha", "beta", "highbeta"]
    n_bands = len(bands)

    fig, axes = plt.subplots(2, n_bands, figsize=(4 * n_bands, 8))

    for i, band in enumerate(bands):
        # Bozukluk ortalaması
        data_dis, channels = extract_channel_band_matrix(df, band, disorder)
        data_healthy, _ = extract_channel_band_matrix(df, band, healthy)
        info = make_info(channels)

        # Üst satır: bozukluk ortalaması
        mean_dis = data_dis.mean(axis=1)
        im1, _ = mne.viz.plot_topomap(
            mean_dis, info, axes=axes[0, i], show=False,
            cmap="RdYlBu_r", contours=5,
            vlim=(np.percentile(mean_dis, 2),
                  np.percentile(mean_dis, 98))
        )
        axes[0, i].set_title(f"{band}\n{disorder}", fontsize=10)
        plt.colorbar(im1, ax=axes[0, i], fraction=0.046)

        # Alt satır: fark
        diff = mean_dis - data_healthy.mean(axis=1)
        vmax = np.abs(diff).max()
        im2, _ = mne.viz.plot_topomap(
            diff, info, axes=axes[1, i], show=False,
            cmap="RdBu_r", contours=5, vlim=(-vmax, vmax)
        )
        axes[1, i].set_title(f"Fark\n({disorder} − Healthy)", fontsize=10)
        plt.colorbar(im2, ax=axes[1, i], fraction=0.046)

    plt.suptitle(f"{disorder} — Bant Bazında Topografik Haritalar",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[OK] {disorder} topografik grid kaydedildi: {save_path}")
    return fig

def plot_all_disorders_all_bands(df: pd.DataFrame,
                                   save_dir: Path | None = None,
                                   healthy: str = "Healthy"):
    """
    Tüm bozukluklar × tüm bantlar için topografik harita.
    İki çıktı üretir:
    1) Her bozukluk için ayrı grid (6 bant yan yana)
    2) Tek büyük grid (7 bozukluk × 6 bant)
    """
    if save_dir is None:
        save_dir = config.FIGURES
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    bands = ["delta", "theta", "alpha", "beta", "highbeta", "gamma"]
    disorders = [d for d in df["label"].unique() if d != healthy]
    disorders = sorted(disorders)

    # 1) Her bozukluk için ayrı grid (6 bant)
    print(f"\n[1/2] Her bozukluk için 6 bantlı grid oluşturuluyor...")
    for disorder in disorders:
        fig, axes = plt.subplots(1, 6, figsize=(24, 4))
        for i, band in enumerate(bands):
            data, channels = extract_channel_band_matrix(df, band, disorder)
            if len(data) == 0:
                axes[i].text(0.5, 0.5, "Veri yok",
                             ha="center", va="center")
                axes[i].set_title(band)
                axes[i].axis("off")
                continue

            mean_power = data.mean(axis=1)
            info = make_info(channels)
            im, _ = mne.viz.plot_topomap(
                mean_power, info, axes=axes[i], show=False,
                cmap="RdYlBu_r", contours=5,
                vlim=(np.percentile(mean_power, 2),
                      np.percentile(mean_power, 98))
            )
            axes[i].set_title(f"{band}", fontsize=11)

        plt.suptitle(f"{disorder} — Tüm Frekans Bantları",
                     fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        out = save_dir / f"topo_{disorder}_allbands.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  [OK] {out.name}")

    # 2) Tek büyük grid: 7 bozukluk × 6 bant
    print(f"\n[2/2] Büyük grid (7 bozukluk × 6 bant) oluşturuluyor...")
    n_dis = len(disorders)
    n_band = len(bands)
    fig, axes = plt.subplots(n_dis, n_band,
                              figsize=(3 * n_band, 3 * n_dis))

    for i, disorder in enumerate(disorders):
        for j, band in enumerate(bands):
            ax = axes[i, j]
            data, channels = extract_channel_band_matrix(df, band, disorder)
            if len(data) == 0:
                ax.text(0.5, 0.5, "—", ha="center", va="center")
                ax.axis("off")
                continue

            mean_power = data.mean(axis=1)
            info = make_info(channels)
            im, _ = mne.viz.plot_topomap(
                mean_power, info, axes=ax, show=False,
                cmap="RdYlBu_r", contours=4,
                vlim=(np.percentile(mean_power, 2),
                      np.percentile(mean_power, 98))
            )
            if i == 0:
                ax.set_title(band, fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(disorder, fontsize=9, fontweight="bold")

    plt.suptitle("Tüm Bozukluklar × Tüm Frekans Bantları — Topografik Haritalar",
                 fontsize=16, fontweight="bold", y=1.00)
    plt.tight_layout()
    out_big = save_dir / "topo_ALL_disorders_ALL_bands.png"
    fig.savefig(out_big, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out_big.name}")

    return out_big

def plot_healthy_all_bands(df: pd.DataFrame,
                             save_dir: Path | None = None,
                             healthy: str = "Healthy"):
    """
    Sağlıklı kontrol grubu için 6 bantlı topografik harita grid'i.
    """
    if save_dir is None:
        save_dir = config.FIGURES
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    bands = ["delta", "theta", "alpha", "beta", "highbeta", "gamma"]

    fig, axes = plt.subplots(1, 6, figsize=(24, 4))
    for i, band in enumerate(bands):
        data, channels = extract_channel_band_matrix(df, band, healthy)
        if len(data) == 0:
            axes[i].text(0.5, 0.5, "Veri yok",
                         ha="center", va="center")
            axes[i].set_title(band)
            axes[i].axis("off")
            continue

        mean_power = data.mean(axis=1)
        info = make_info(channels)
        im, _ = mne.viz.plot_topomap(
            mean_power, info, axes=axes[i], show=False,
            cmap="RdYlBu_r", contours=5,
            vlim=(np.percentile(mean_power, 2),
                  np.percentile(mean_power, 98))
        )
        axes[i].set_title(f"{band}", fontsize=11)

    plt.suptitle(f"{healthy} — Tüm Frekans Bantları",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = save_dir / f"topo_{healthy}_allbands.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out.name}")
    return out