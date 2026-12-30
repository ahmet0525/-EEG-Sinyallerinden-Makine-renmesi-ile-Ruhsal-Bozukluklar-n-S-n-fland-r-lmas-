from src import csv_loader, binary_xgboost

df = csv_loader.load_eeg_csv()
feats = csv_loader.get_feature_columns(df)
print("=== IKILI SINIFLANDIRMA (XGBoost) ===")
sonuc = binary_xgboost.run_binary_xgboost(df, feats)
sonuc.to_csv("results/tables/binary_classification_xgb.csv", index=False)
print()
print(sonuc.to_string())
