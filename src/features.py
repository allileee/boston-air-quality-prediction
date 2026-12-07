from pathlib import Path

import numpy as np
import pandas as pd

BAD_THRESHOLD = 50

FEATURES = [
    "pm25", "ozone", "no2", "co", "aqi",
    "aqi_lag1", "aqi_lag3", "aqi_lag7",
    "pm25_lag1", "ozone_lag1", "no2_lag1",
    "aqi_roll7", "pm25_roll7", "ozone_roll7",
    "temperature_2m_max", "temperature_2m_min", "temp_range",
    "precipitation_sum", "wind_speed_10m_max", "wind_sin", "wind_cos",
    "relative_humidity_2m_mean", "surface_pressure_mean",
    "month", "day_of_week", "doy_sin", "doy_cos",
]


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    # lagged values (the table has one row per calendar day, so these are true calendar lags)
    for lag in [1, 3, 7]:
        df[f"aqi_lag{lag}"] = df["aqi"].shift(lag)
    for col in ["pm25", "ozone", "no2"]:
        df[f"{col}_lag1"] = df[col].shift(1)

    # rolling averages over the days that have readings
    for col in ["aqi", "pm25", "ozone"]:
        df[f"{col}_roll7"] = df[col].rolling(7, min_periods=3).mean()

    # calendar
    df["month"] = df.index.month
    df["day_of_week"] = df.index.dayofweek
    doy = df.index.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # wind direction
    rad = np.deg2rad(df["wind_direction_10m_dominant"])
    df["wind_sin"] = np.sin(rad)
    df["wind_cos"] = np.cos(rad)

    # temperature
    df["temp_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]

    # ignore (drop) any day with a missing feature or a missing target; nothing is filled in
    df = df.dropna(subset=FEATURES + ["aqi_tomorrow"])

    # target (computed after the drop, so a missing value can never become a 0)
    df["bad_tomorrow"] = (df["aqi_tomorrow"] > BAD_THRESHOLD).astype(int)
    return df


def split_by_year(df: pd.DataFrame):
    train = df.loc[:"2022"]
    val = df.loc["2023"]
    test = df.loc["2024":]
    return train, val, test


if __name__ == "__main__":
    data = pd.read_csv("data/processed/dataset.csv", parse_dates=["date"], index_col="date")
    df = add_features(data)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df.to_csv("data/processed/features.csv", index_label="date")

    total = data.groupby(data.index.year).size()
    kept = df.groupby(df.index.year).size().reindex(total.index, fill_value=0)
    print(pd.DataFrame({"total_days": total, "kept": kept, "dropped": total - kept}))

    train, val, test = split_by_year(df)
    print("shape:", df.shape)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(name, len(part), "rows, share bad:", round(part["bad_tomorrow"].mean(), 3))