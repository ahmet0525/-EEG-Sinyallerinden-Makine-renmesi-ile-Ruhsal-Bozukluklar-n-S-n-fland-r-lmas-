"""Tek bozukluk testi: Schizophrenia vs Healthy."""
from src import csv_loader, ml_models, feature_selection

df = csv_loader.load_eeg_csv()
feats = csv_loader.get_feature_columns(df)
X = csv_loader.clean_features(df, feats)

mask = (df["label"] == "Schizophrenia") | (df["label"] == "Healthy")
X_sub = X[mask].reset_index(drop=True)
y_sub = df.loc[mask, "label"].reset_index(drop=True)
groups_sub = df.loc[mask, "subject_id"].reset_index(drop=True)

kbest, _ = feature_selection.select_kbest(X_sub, y_sub, k=200)
X_sub = X_sub[kbest]

model = ml_models.get_models()["SVM"]
sonuc = ml_models.evaluate_model(X_sub, y_sub, groups_sub, model)

print("Schizophrenia vs Healthy:")
print(f"  Acc = {sonuc['accuracy_mean']:.3f}")
print(f"  F1  = {sonuc['f1_mean']:.3f}")
print(f"  AUC = {sonuc['auc_mean']:.3f}")