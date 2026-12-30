"""
İstatistiksel analiz: Mann-Whitney U + FDR düzeltmesi + Cohen's d.
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def compare_disorders_vs_healthy(df: pd.DataFrame,
                                  feature_cols: list,
                                  healthy_label: str = "Healthy_control"):
    """
    Her bozukluk vs sağlıklı: Mann-Whitney U + FDR düzeltmesi.
    """
    results = []
    healthy = df[df["label"] == healthy_label]
    disorders = [d for d in df["label"].unique() if d != healthy_label]

    for disorder in disorders:
        dis = df[df["label"] == disorder]
        for col in feature_cols:
            if col not in df.columns:
                continue
            a, b = dis[col].dropna(), healthy[col].dropna()
            if len(a) < 3 or len(b) < 3:
                continue
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            pooled_std = np.sqrt((a.std()**2 + b.std()**2) / 2) + 1e-12
            cohens_d = (a.mean() - b.mean()) / pooled_std
            results.append({
                "disorder": disorder,
                "feature": col,
                "U": u,
                "p_raw": p,
                "cohens_d": cohens_d,
                "mean_disorder": a.mean(),
                "mean_healthy": b.mean(),
            })

    res_df = pd.DataFrame(results)
    if len(res_df) > 0:
        res_df["p_fdr"] = multipletests(res_df["p_raw"],
                                         method="fdr_bh")[1]
        res_df["significant"] = res_df["p_fdr"] < 0.05
    return res_df


def band_level_summary(stats_df: pd.DataFrame) -> pd.DataFrame:
    """Özellik adından bant ve kanal çıkarıp özet tablo üretir."""
    from . import config

    def parse(name):
        for band in config.BANDS:
            if name.endswith("_" + band):
                return band, name[:-len(band) - 1]
        return "unknown", name

    stats_df[["band", "channel"]] = stats_df["feature"].apply(
        lambda x: pd.Series(parse(x))
    )
    return stats_df