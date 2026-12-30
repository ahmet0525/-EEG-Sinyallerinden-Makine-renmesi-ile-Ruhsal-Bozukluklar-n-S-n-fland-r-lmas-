from src import csv_loader, shap_analysis

df = csv_loader.load_eeg_csv()
feats = csv_loader.get_feature_columns(df)
print("=== SHAP ANALIZI ===")
sonuc = shap_analysis.run_all_disorders_shap(df, feats, top_n=10)
sonuc.to_csv("results/tables/shap_importance.csv", index=False)
print()
print("=== TAM TABLO ===")
print(sonuc.to_string())
