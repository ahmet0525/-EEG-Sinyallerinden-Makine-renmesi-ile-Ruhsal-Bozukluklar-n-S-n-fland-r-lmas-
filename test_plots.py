from src import csv_loader, plots
import pandas as pd

df = csv_loader.load_eeg_csv()
feats = csv_loader.get_feature_columns(df)

# 1) ROC eğrileri (SVM)
print("1) ROC eğrileri çiziliyor...")
plots.plot_roc_curves(df, feats, model_name="SVM",
                      save_path="results/figures/roc_svm.png")

# 2) SHAP bar chart
print("2) SHAP bar chart çiziliyor...")
shap_df = pd.read_csv("results/tables/shap_importance.csv")
plots.plot_shap_bar(shap_df,
                    save_path="results/figures/shap_top5.png")

# 3) Model karşılaştırma
print("3) Model karşılaştırma çiziliyor...")
svm_df = pd.read_csv("results/tables/binary_classification_svm.csv")
xgb_df = pd.read_csv("results/tables/binary_classification_xgb.csv")
plots.plot_model_comparison(svm_df, xgb_df,
                             save_path="results/figures/model_comparison.png")

# 4) Karışıklık matrisleri
print("4) Karışıklık matrisleri çiziliyor...")
plots.plot_confusion_matrices(df, feats, model_name="SVM",
                               save_path="results/figures/confusion_svm.png")

print("Tüm görseller hazır!")
