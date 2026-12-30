"""
CSV tabanlı uçtan uca pipeline:
yükleme → temizleme → istatistik → ML → kaydetme.
Kullanım: python -m src.pipeline
"""
import pandas as pd
import numpy as np
from . import config, csv_loader, stats_analysis, ml_models


def run_pipeline():
    print("=" * 60)
    print("BİYOSİNYAL ANALİZ PIPELINE (CSV) BAŞLIYOR")
    print("=" * 60)

    # 1) Veriyi yükle
    df = csv_loader.load_eeg_csv()

    # 2) Özellik kolonları
    feature_cols = csv_loader.get_feature_columns(df)
    print(f"[OK] Özellik sayısı: {len(feature_cols)}")

    # 3) Eksik değer temizliği
    X = csv_loader.clean_features(df, feature_cols)
    print(f"[OK] X boyutu: {X.shape}")

    # 4) İstatistiksel analiz (her bozukluk vs Healthy)
    print("\n" + "=" * 60)
    print("[İSTATİSTİK] Mann-Whitney U + FDR düzeltmesi")
    print("=" * 60)

    stats_input = X.copy()
    stats_input["label"] = df["label"].values

    stats_df = stats_analysis.compare_disorders_vs_healthy(
        stats_input, feature_cols, healthy_label="Healthy"
    )
    stats_df = stats_analysis.band_level_summary(stats_df)
    stats_df.to_csv(config.TABLES / "stats_comparison.csv", index=False)

    n_sig = int(stats_df["significant"].sum())
    print(f"[OK] {n_sig} / {len(stats_df)} test anlamlı (FDR < 0.05)")
    print(f"     Tablo: {config.TABLES / 'stats_comparison.csv'}")

    # En anlamlı 10 özellik
    print("\n[En anlamlı 10 test]")
    top10 = stats_df.sort_values("p_fdr").head(10)
    for _, row in top10.iterrows():
        print(f"  {row['disorder']:15s} | {row['feature']:30s} | "
              f"p_fdr={row['p_fdr']:.2e} | d={row['cohens_d']:+.2f}")

    # 5) Makine öğrenmesi
    print("\n" + "=" * 60)
    print("[ML] Kişi-bazlı StratifiedGroupKFold (5 kat) + SMOTE")
    print("=" * 60)

    models = ml_models.get_models()
    sonuclar = {}

    for name, model in models.items():
        try:
            sonuc = ml_models.evaluate_model(
                X, df["label"], df["subject_id"],
                model, use_smote=True
            )
            sonuclar[name] = {
                "accuracy_mean": sonuc["accuracy_mean"],
                "accuracy_std": sonuc["accuracy_std"],
                "f1_mean": sonuc["f1_mean"],
                "f1_std": sonuc["f1_std"],
                "auc_mean": sonuc["auc_mean"],
            }
            print(f"  {name:15s} | Acc={sonuc['accuracy_mean']:.3f} | "
                  f"F1={sonuc['f1_mean']:.3f} | AUC={sonuc['auc_mean']:.3f}")
        except Exception as e:
            print(f"  {name} HATA: {e}")

    ml_df = pd.DataFrame(sonuclar).T
    ml_df.to_csv(config.TABLES / "ml_results.csv")
    print(f"\n[OK] ML sonuçları: {config.TABLES / 'ml_results.csv'}")

    # 6) Özet
    print("\n" + "=" * 60)
    print("PIPELINE TAMAMLANDI")
    print("=" * 60)
    print(f"  Kişi sayısı      : {len(df)}")
    print(f"  Özellik sayısı   : {len(feature_cols)}")
    print(f"  Sınıf sayısı     : {df['label'].nunique()}")
    print(f"  Anlamlı test     : {n_sig}")
    print(f"  Çıktılar         : {config.TABLES}")


if __name__ == "__main__":
    run_pipeline()