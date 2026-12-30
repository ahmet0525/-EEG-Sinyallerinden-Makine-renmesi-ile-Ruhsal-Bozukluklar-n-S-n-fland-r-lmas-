"""
Rapor için görselleştirmeler:
1) ROC eğrileri (ikili sınıflandırma)
2) SHAP bar chart
3) Model karşılaştırma
4) Karışıklık matrisleri
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_curve, auc
from . import config, csv_loader, ml_models, feature_selection

# Stil
plt.rcParams["figure.dpi"] = 150
plt.rcParams["font.size"] = 10
sns.set_style("whitegrid")


def plot_roc_curves(df: pd.DataFrame, feature_cols: list,
                     model_name: str = "SVM",
                     save_path: Path | None = None):
    """
    Tüm bozukluklar için ROC eğrileri tek grafikte.
    """
    X_full = csv_loader.clean_features(df, feature_cols)
    healthy_mask = df["label"] == "Healthy"
    disorders = [d for d in df["label"].unique() if d != "Healthy"]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(disorders)))

    for i, disorder in enumerate(disorders):
        mask = (df["label"] == disorder) | healthy_mask
        X_sub = X_full[mask].reset_index(drop=True)
        y_sub = (df.loc[mask, "label"] == disorder).astype(int).values

        kbest, _ = feature_selection.select_kbest(X_sub, y_sub, k=200)
        X_sub = X_sub[kbest]

        # Model eğit (tüm veri — ROC için)
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_sub.values)

        model = ml_models.get_models()[model_name]
        model.fit(X_scaled, y_sub)

        y_proba = model.predict_proba(X_scaled)[:, 1]
        fpr, tpr, _ = roc_curve(y_sub, y_proba)
        roc_auc = auc(fpr, tpr)

        ax.plot(fpr, tpr, color=colors[i], lw=2,
                label=f"{disorder} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Rastgele (AUC = 0.500)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Yanlış Pozitif Oranı (FPR)")
    ax.set_ylabel("Doğru Pozitif Oranı (TPR)")
    ax.set_title(f"ROC Eğrileri — {model_name} (İkili Sınıflandırma)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[OK] ROC eğrisi kaydedildi: {save_path}")
    return fig


def plot_shap_bar(shap_df: pd.DataFrame,
                   save_path: Path | None = None,
                   top_n: int = 5):
    """
    Her bozukluk için en önemli top_n özelliği bar chart.
    """
    disorders = shap_df["disorder"].unique()
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for i, disorder in enumerate(disorders):
        sub = shap_df[shap_df["disorder"] == disorder].head(top_n)
        ax = axes[i]
        ax.barh(range(len(sub)), sub["shap_importance"].values,
                color="steelblue")
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(sub["feature"].values, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("SHAP Önemi")
        ax.set_title(f"{disorder}", fontsize=11, fontweight="bold")

    plt.suptitle("Her Bozukluk İçin En Önemli EEG Özellikleri (SHAP)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[OK] SHAP bar chart kaydedildi: {save_path}")
    return fig


def plot_model_comparison(svm_df: pd.DataFrame, xgb_df: pd.DataFrame,
                           save_path: Path | None = None):
    """
    SVM vs XGBoost karşılaştırma bar chart.
    """
    merged = svm_df.merge(xgb_df, on="disorder",
                           suffixes=("_svm", "_xgb"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Accuracy
    x = np.arange(len(merged))
    width = 0.35
    axes[0].bar(x - width/2, merged["accuracy_svm"], width,
                label="SVM", color="steelblue")
    axes[0].bar(x + width/2, merged["accuracy_xgb"], width,
                label="XGBoost", color="coral")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(merged["disorder"], rotation=30, ha="right")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Accuracy Karşılaştırması")
    axes[0].legend()
    axes[0].set_ylim([0.5, 1.0])

    # AUC
    axes[1].bar(x - width/2, merged["auc_svm"], width,
                label="SVM", color="steelblue")
    axes[1].bar(x + width/2, merged["auc_xgb"], width,
                label="XGBoost", color="coral")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(merged["disorder"], rotation=30, ha="right")
    axes[1].set_ylabel("AUC")
    axes[1].set_title("AUC Karşılaştırması")
    axes[1].legend()
    axes[1].set_ylim([0.5, 1.0])

    plt.suptitle("SVM vs XGBoost — İkili Sınıflandırma",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[OK] Model karşılaştırma kaydedildi: {save_path}")
    return fig


def plot_confusion_matrices(df: pd.DataFrame, feature_cols: list,
                              model_name: str = "SVM",
                              save_path: Path | None = None):
    """
    Her bozukluk için karışıklık matrisi (2x2).
    """
    X_full = csv_loader.clean_features(df, feature_cols)
    healthy_mask = df["label"] == "Healthy"
    disorders = [d for d in df["label"].unique() if d != "Healthy"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import confusion_matrix
    from imblearn.over_sampling import SMOTE

    for i, disorder in enumerate(disorders):
        mask = (df["label"] == disorder) | healthy_mask
        X_sub = X_full[mask].reset_index(drop=True)
        y_sub = (df.loc[mask, "label"] == disorder).astype(int).reset_index(drop=True)
        groups_sub = df.loc[mask, "subject_id"].reset_index(drop=True)

        kbest, _ = feature_selection.select_kbest(X_sub, y_sub, k=200)
        X_sub = X_sub[kbest]

        cv = StratifiedGroupKFold(n_splits=5)
        cm_total = np.zeros((2, 2), dtype=int)

        for train_idx, test_idx in cv.split(X_sub, y_sub, groups_sub):
            X_tr = X_sub.iloc[train_idx].values
            X_te = X_sub.iloc[test_idx].values
            y_tr = y_sub.iloc[train_idx].values
            y_te = y_sub.iloc[test_idx].values

            sm = SMOTE(random_state=42)
            X_tr, y_tr = sm.fit_resample(X_tr, y_tr)

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)

            model = ml_models.get_models()[model_name]
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_te)
            cm_total += confusion_matrix(y_te, y_pred)

        ax = axes[i]
        sns.heatmap(cm_total, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Sağlıklı", disorder],
                    yticklabels=["Sağlıklı", disorder], ax=ax,
                    cbar=False)
        ax.set_title(f"{disorder}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Gerçek")
        ax.set_xlabel("Tahmin")

    plt.suptitle(f"Karışıklık Matrisleri — {model_name}",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[OK] Karışıklık matrisleri kaydedildi: {save_path}")
    return fig