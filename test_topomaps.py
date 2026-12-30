from src import csv_loader, topomaps

df = csv_loader.load_eeg_csv()

# 1) Şizofreni delta fark haritası
print("1) Sizofreni delta fark haritasi...")
topomaps.plot_difference_topomap(df, "delta", "Schizophrenia",
                                  save_path="results/figures/topo_schiz_delta_diff.png")

# 2) OKB teta fark haritası
print("2) OKB teta fark haritasi...")
topomaps.plot_difference_topomap(df, "theta", "OCD",
                                  save_path="results/figures/topo_ocd_theta_diff.png")

# 3) Sizofreni bant grid
print("3) Sizofreni bant grid...")
topomaps.plot_band_grid(df, "Schizophrenia",
                         save_path="results/figures/topo_schiz_grid.png")

# 4) OKB bant grid
print("4) OKB bant grid...")
topomaps.plot_band_grid(df, "OCD",
                         save_path="results/figures/topo_ocd_grid.png")

# 5) Tum bozukluklar icin delta fark
print("5) Tum bozukluklar delta fark...")
for d in ["Schizophrenia", "OCD", "Anxiety", "Trauma_stress",
          "Addictive", "Mood"]:
    topomaps.plot_difference_topomap(
        df, "delta", d,
        save_path=f"results/figures/topo_{d}_delta_diff.png"
    )

print("Tum topografik haritalar hazir!")
