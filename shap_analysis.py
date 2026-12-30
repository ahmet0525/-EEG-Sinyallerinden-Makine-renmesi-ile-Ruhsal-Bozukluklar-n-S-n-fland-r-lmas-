"""
SHAP analizi: Her bozukluk için en önemli EEG özellikleri.
XGBoost modeli üzerinden TreeExplainer ile.
"""
import pandas as pd
import numpy as np
import shap
from . import config, csv_loader, ml_models, feature_selection


def analyze_disorder_shap(df: pd.DataFrame, feature_cols: list,
                            disorder: str, top_n: int = 10):
    """
    Tek bozukluk için SHAP analizi.
    Dönüş: DataFrame — en önemli top_n özellik.
    """
    X_full = csv_loader.clean_features(df, feature_cols)

    mask = (df["label"] == disorder) | (df["label"] == "Healthy")
    X_sub = X_full[mask].reset_index(drop=True)
    y_sub = df.loc[mask, "label"].reset_index(drop=True)

    # Özellik seçimi
    kbest_cols, _ = feature_selection.select_kbest(
        X_sub, y_sub, k=min(200, X_sub.shape[1])
    )
    X_sub = X_sub[kbest_cols]

    # XGBoost eğit (tüm veri üzerinde — SHAP için)
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_enc = le.fit_transform(y_sub)

    model = ml_models.get_models()["XGBoost"]
    model.fit(X_sub.values, y_enc)

    # SHAP değerleri
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sub.values)

    # İkili sınıflandırmada shap_values bir liste olabilir
    if isinstance(shap_values, list):
        # Pozitif sınıf (bozukluk) için SHAP değerleri
        sv = shap_values[1]
    else:
        sv = shap_values

    # Ortalama |SHAP| — özellik önem sıralaması
    mean_abs_shap = np.abs(sv).mean(axis=0)

    # En önemli top_n
    top_idx = np.argsort(mean_abs_shap)[::-1][:top_n]

    result = pd.DataFrame({
        "disorder": disorder,
        "rank": range(1, top_n + 1),
        "feature": [kbest_cols[i] for i in top_idx],
        "shap_importance": mean_abs_shap[top_idx],
    })

    return result


def run_all_disorders_shap(df: pd.DataFrame, feature_cols: list,
                            top_n: int = 10):
    """Tüm bozukluklar için SHAP analizi."""
    disorders = [d for d in df["label"].unique() if d != "Healthy"]
    all_results = []

    for disorder in disorders:
        print(f"\n[{disorder}] SHAP analizi...")
        try:
            res = analyze_disorder_shap(df, feature_cols, disorder,
                                          top_n=top_n)
            all_results.append(res)
            print("  En önemli 5 özellik:")
            for _, row in res.head(5).iterrows():
                print(f"    {row['rank']}. {row['feature']:30s} "
                      f"SHAP={row['shap_importance']:.4f}")
        except Exception as e:
            print(f"  HATA: {e}")

    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        return combined
    return pd.DataFrame()