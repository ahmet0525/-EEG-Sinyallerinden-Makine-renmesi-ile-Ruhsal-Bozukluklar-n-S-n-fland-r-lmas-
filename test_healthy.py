from src import csv_loader, topomaps

df = csv_loader.load_eeg_csv()
topomaps.plot_healthy_all_bands(df)
print("Saglikli kontrol topografik haritasi hazir!")
