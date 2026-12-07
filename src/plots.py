from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import YEARS

FIG_DIR = Path("figures/data")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# EDA uses the full dataset: every day that has an AQI value
df = pd.read_csv("data/processed/dataset.csv", parse_dates=["date"], index_col="date")
aqi = df["aqi"].dropna()
bad_today = aqi > 50

# AQI over time
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(aqi.index, aqi, linewidth=0.6)
ax.axhline(50, color="red", linestyle="--", label="Moderate threshold (50)")
ax.set_ylabel("Daily AQI")
ax.set_title(f"Boston (Suffolk County) daily AQI, {YEARS[0]}-{YEARS[-1]}")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR /"aqi_timeseries.png", dpi=150)
plt.close(fig)

# Share of bad days by month
fig, ax = plt.subplots(figsize=(8, 4))
bad_today.groupby(aqi.index.month).mean().plot.bar(ax=ax)
ax.set_xlabel("Month")
ax.set_ylabel("Share of days with AQI > 50")
ax.set_title("Seasonality of Moderate-or-worse days")
fig.tight_layout()
fig.savefig(FIG_DIR /"bad_days_by_month.png", dpi=150)
plt.close(fig)

# Share of bad days by year
fig, ax = plt.subplots(figsize=(8, 4))
bad_today.groupby(aqi.index.year).mean().plot.bar(ax=ax)
ax.set_xlabel("Year")
ax.set_ylabel("Share of days with AQI > 50")
ax.set_title("Moderate-or-worse days by year")
fig.tight_layout()
fig.savefig(FIG_DIR /"bad_days_by_year.png", dpi=150)
plt.close(fig)

# Which pollutant defines the AQI (PM10 omitted: it defined essentially no days)
aqi_raw = pd.concat(
    [pd.read_csv(f"data/raw/epa_aqi_{y}.csv") for y in YEARS]
)
counts = aqi_raw["Defining Parameter"].value_counts()
counts = counts.drop("PM10", errors="ignore")

fig, ax = plt.subplots(figsize=(7, 4))
counts.plot.bar(ax=ax)
ax.set_ylabel("Number of days")
ax.set_title("Pollutant that set the daily AQI")
fig.tight_layout()
fig.savefig(FIG_DIR /"defining_parameter.png", dpi=150)
plt.close(fig)

# Missing readings per year (these days are dropped before modeling)
pollutants = ["pm25", "ozone", "no2", "co"]
missing = df[pollutants].isna().groupby(df.index.year).sum()
fig, ax = plt.subplots(figsize=(9, 4))
missing.plot.bar(ax=ax)
ax.set_xlabel("Year")
ax.set_ylabel("Days with no reading")
ax.set_title("Missing pollutant readings by year")
fig.tight_layout()
fig.savefig(FIG_DIR /"missing_by_year.png", dpi=150)
plt.close(fig)

# Correlation heatmap (pandas uses every day where both columns have values)
cols = ["pm25", "ozone", "no2", "co", "aqi", "aqi_tomorrow",
        "temperature_2m_max", "precipitation_sum", "wind_speed_10m_max",
        "relative_humidity_2m_mean", "surface_pressure_mean"]
corr = df[cols].corr()
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(cols, rotation=90)
ax.set_yticks(range(len(cols)))
ax.set_yticklabels(cols)
fig.colorbar(im, label="Correlation")
ax.set_title("Correlation of pollutants, weather, and AQI")
fig.tight_layout()
fig.savefig(FIG_DIR /"correlation_heatmap.png", dpi=150)
plt.close(fig)

print("saved 6 figures to figures/data")