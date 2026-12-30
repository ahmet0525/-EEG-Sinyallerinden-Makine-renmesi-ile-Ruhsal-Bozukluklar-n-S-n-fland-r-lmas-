"""
Özellik seçimi: SelectKBest, RFE, mutual information.
1140 özellikten en bilgilendirici alt kümeyi seçer.
"""
import pandas as pd
import numpy as np
from sklearn.feature_selection import (SelectKBest, f_classif,
                                        mutual_info_classif,
                                        RFE)
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


def select_kbest(X: pd.DataFrame, y: pd.Series, k: int = 200):
    """ANOVA F-test ile en iyi k özellik."""
    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(X, y)
    mask = selector.get_support()
    return list(X.columns[mask]), selector.scores_


def select_mutual_info(X: pd.DataFrame, y: pd.Series, k: int = 200):
    """Mutual information ile en iyi k özellik."""
    mi = mutual_info_classif(X, y, random_state=42)
    idx = np.argsort(mi)[::-1][:k]
    return list(X.columns[idx]), mi


def select_rfe(X: pd.DataFrame, y: pd.Series, k: int = 200):
    """Recursive Feature Elimination (RandomForest ile)."""
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    estimator = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
    )
    rfe = RFE(estimator, n_features_to_select=k, step=50)
    rfe.fit(X, y_enc)
    mask = rfe.support_
    return list(X.columns[mask]), rfe.ranking_


def compare_feature_sets(X, y, groups, feature_sets: dict,
                          model_name: str = "SVM"):
    """
    Farklı özellik setlerini aynı modelle karşılaştır.
    feature_sets: {"all": [...], "kbest_200": [...], ...}
    """
    from . import ml_models
    results = []
    models = ml_models.get_models()
    model = models[model_name]

    for name, cols in feature_sets.items():
        X_sub = X[cols]
        try:
            sonuc = ml_models.evaluate_model(
                X_sub, y, groups, model, use_smote=True
            )
            results.append({
                "feature_set": name,
                "n_features": len(cols),
                "accuracy": sonuc["accuracy_mean"],
                "f1": sonuc["f1_mean"],
                "auc": sonuc["auc_mean"],
            })
            print(f"  {name:20s} ({len(cols):4d} özellik) | "
                  f"Acc={sonuc['accuracy_mean']:.3f} | "
                  f"F1={sonuc['f1_mean']:.3f} | "
                  f"AUC={sonuc['auc_mean']:.3f}")
        except Exception as e:
            print(f"  {name} HATA: {e}")

    return pd.DataFrame(results)