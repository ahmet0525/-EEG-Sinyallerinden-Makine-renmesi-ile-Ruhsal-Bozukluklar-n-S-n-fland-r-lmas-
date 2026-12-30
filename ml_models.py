"""
Makine öğrenmesi: kişi-bazlı StratifiedGroupKFold + SMOTE + SHAP.
İkili ve çoklu sınıflandırma için AUC düzeltmesi yapıldı.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, f1_score,
                              roc_auc_score, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

def evaluate_model(X, y, groups, model, use_smote=True, n_splits=5):
    """
    Kişi-bazlı CV. X: DataFrame, y: Series (str veya int),
    groups: Series (kişi ID).
    İkili ve çoklu sınıflandırmayı otomatik algılar.
    """
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    n_classes = len(np.unique(y_enc))

    cv = StratifiedGroupKFold(n_splits=n_splits)
    accs, f1s, aucs = [], [], []
    y_true_all, y_pred_all = [], []

    for train_idx, test_idx in cv.split(X, y_enc, groups):
        X_tr = X.iloc[train_idx].values
        X_te = X.iloc[test_idx].values
        y_tr, y_te = y_enc[train_idx], y_enc[test_idx]

        if use_smote:
            try:
                sm = SMOTE(random_state=42)
                X_tr, y_tr = sm.fit_resample(X_tr, y_tr)
            except ValueError:
                pass  # sınıf azsa SMOTE atla

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)

        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        y_proba = model.predict_proba(X_te)

        accs.append(accuracy_score(y_te, y_pred))
        f1s.append(f1_score(y_te, y_pred, average="macro",
                             zero_division=0))

        # AUC: ikili vs çoklu sınıf
        try:
            if n_classes == 2:
                aucs.append(roc_auc_score(y_te, y_proba[:, 1]))
            else:
                aucs.append(roc_auc_score(y_te, y_proba,
                                           multi_class="ovr"))
        except ValueError:
            aucs.append(np.nan)

        y_true_all.extend(y_te)
        y_pred_all.extend(y_pred)

    return {
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s)),
        "auc_mean": float(np.nanmean(aucs)) if not np.all(np.isnan(aucs)) else float("nan"),
        "confusion_matrix": confusion_matrix(y_true_all, y_pred_all),
        "classes": list(le.classes_),
    }


def get_models() -> dict:
    """Karşılaştırma için model sözlüğü."""
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=500, max_depth=15,
            random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            eval_metric="mlogloss",
            random_state=42, n_jobs=-1
        ),
        "SVM": SVC(
            kernel="rbf", C=10, gamma="scale",
            probability=True, random_state=42
        ),
    }


def shap_importance(model, X_train, X_test, feature_names, top_n=15):
    """Tree tabanlı modeller için ortalama |SHAP| sıralaması."""
    import shap
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_test)
    if isinstance(sv, list):
        mean_abs = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
    else:
        mean_abs = np.abs(sv).mean(axis=0)
    return (pd.DataFrame({
        "feature": feature_names,
        "shap_importance": mean_abs,
    }).sort_values("shap_importance", ascending=False)
      .head(top_n).reset_index(drop=True))