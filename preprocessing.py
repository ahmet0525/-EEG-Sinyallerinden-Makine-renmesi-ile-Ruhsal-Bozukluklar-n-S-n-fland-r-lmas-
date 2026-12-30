"""
EEG ön işleme: yükleme, filtreleme, ICA, epoching, bant güçleri.
"""
import mne
import numpy as np
import pandas as pd
from pathlib import Path
from . import config

mne.set_log_level("WARNING")


def load_raw_edf(filepath: Path, montage: str = "standard_1020"):
    """EDF dosyasını yükle, 19 kanala indir, montaj ata."""
    raw = mne.io.read_raw_edf(str(filepath), preload=True)

    available = [ch for ch in config.CHANNELS_19 if ch in raw.ch_names]
    if len(available) >= 10:
        raw.pick_channels(available)

    raw.set_montage(montage, on_missing="ignore")
    return raw


def preprocess(raw, ica_remove: bool = True):
    """
    1) 128 Hz'e yeniden örnekle
    2) 0.5–45 Hz bandpass
    3) (opsiyonel) ICA ile artifact temizliği
    """
    raw = raw.copy()
    raw.resample(config.SFREQ_TARGET)
    raw.filter(config.FILTER_LOW, config.FILTER_HIGH,
               fir_design="firwin", verbose=False)

    if ica_remove:
        ica = mne.preprocessing.ICA(
            n_components=0.95,
            random_state=config.RANDOM_SEED,
            method="fastica"
        )
        ica.fit(raw)
        ica.apply(raw, exclude=ica.exclude)

    return raw


def make_epochs(raw, label: str, subject_id: str):
    """2 sn'lik epoch'lar oluştur, metadata ile döndür."""
    events = mne.make_fixed_length_events(
        raw, duration=config.EPOCH_LENGTH,
        overlap=config.EPOCH_LENGTH * config.EPOCH_OVERLAP
    )
    epochs = mne.Epochs(
        raw, events, tmin=0, tmax=config.EPOCH_LENGTH,
        baseline=None, preload=True, verbose=False
    )
    epochs.metadata = pd.DataFrame({
        "subject_id": [subject_id] * len(epochs),
        "label": [label] * len(epochs),
    })
    return epochs


def compute_band_powers(epochs) -> pd.DataFrame:
    """
    Her epoch için 19 kanal × 6 bant gücü (Welch PSD) çıkarır.
    Dönüş: DataFrame — satır = epoch, kolon = KANAL_BANT
    """
    psd = epochs.compute_psd(
        method="welch", fmin=1, fmax=40,
        n_fft=256, verbose=False
    )
    freqs = psd.freqs
    data = psd.get_data()  # (n_epochs, n_channels, n_freqs)

    rows = []
    for ep_idx in range(data.shape[0]):
        row = {}
        for ch_idx, ch in enumerate(epochs.ch_names):
            spectrum = data[ep_idx, ch_idx]
            for band, (lo, hi) in config.BANDS.items():
                mask = (freqs >= lo) & (freqs < hi)
                power = spectrum[mask].mean()
                row[f"{ch}_{band}"] = float(power)
        rows.append(row)

    df = pd.DataFrame(rows)
    df["subject_id"] = epochs.metadata["subject_id"].values
    df["label"] = epochs.metadata["label"].values
    return df