"""
İkili sınıflandırma: XGBoost ile her bozukluk vs Healthy.
SVM sonuçlarıyla karşılaştırma için.
"""
import pandas as pd
import numpy as np
from . import config, csv_loader, ml_models, feature_selection


def run_binary_xgboost(df: pd.DataFrame, feature_cols: list):
    """Her bozukluk vs Healthy için XGBoost ikili sınıflandırma."""
    X_full = csv_loader.clean_features(df, feature_cols)
    healthy_mask = df["label"] == "Healthy"
    disorders = [d for d in df["label"].unique() if d != "Healthy"]

    model = ml_models.get_models()["XGBoost"]
    results = []

    for disorder in disorders:
        print(f"\n[{disorder} vs Healthy]")

        mask = (df["label"] == disorder) | healthy_mask
        X_sub = X_full[mask].reset_index(drop=True)
        y_sub = df.loc[mask, "label"].reset_index(drop=True)
        groups_sub = df.loc[mask, "subject_id"].reset_index(drop=True)

        kbest_cols, _ = feature_selection.select_kbest(
            X_sub, y_sub, k=min(200, X_sub.shape[1])
        )
        X_sub = X_sub[kbest_cols]

        try:
            sonuc = ml_models.evaluate_model(
                X_sub, y_sub, groups_sub, model, use_smote=True, n_splits=5
            )
            results.append({
                "disorder": disorder,
                "n_disorder": int((y_sub == disorder).sum()),
                "n_healthy": int((y_sub == "Healthy").sum()),
                "accuracy": sonuc["accuracy_mean"],
                "f1": sonuc["f1_mean"],
                "auc": sonuc["auc_mean"],
            })
            print(f"  Acc={sonuc['accuracy_mean']:.3f} | "
                  f"F1={sonuc['f1_mean']:.3f} | "
                  f"AUC={sonuc['auc_mean']:.3f}")
        except Exception as e:
            print(f"  HATA: {e}")

    return pd.DataFrame(results)