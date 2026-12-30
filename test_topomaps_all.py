from src import csv_loader, topomaps

df = csv_loader.load_eeg_csv()
topomaps.plot_all_disorders_all_bands(df)
print("Tum gridler hazir!")
