"""Tests for the feature pipeline. They use small synthetic data, so no downloads are needed.

Run from the repo root:  python -m pytest
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from features import FEATURES, add_features, split_by_year  # noqa: E402

ONE_DAY = pd.Timedelta(days=1)


def make_data(n=400, start="2022-11-01"):
    """One row per calendar day with the columns that dataset.csv has."""
    rng = np.random.default_rng(0)
    idx = pd.date_range(start, periods=n, freq="D", name="date")
    df = pd.DataFrame(
        {
            "pm25": rng.uniform(2, 20, n),
            "ozone": rng.uniform(10, 60, n),
            "no2": rng.uniform(5, 30, n),
            "co": rng.uniform(0.1, 0.8, n),
            "aqi": rng.integers(20, 90, n).astype(float),
            "temperature_2m_max": rng.uniform(-5, 35, n),
            "temperature_2m_min": rng.uniform(-15, 20, n),
            "precipitation_sum": rng.uniform(0, 20, n),
            "wind_speed_10m_max": rng.uniform(5, 40, n),
            "wind_direction_10m_dominant": rng.uniform(0, 360, n),
            "relative_humidity_2m_mean": rng.uniform(30, 100, n),
            "surface_pressure_mean": rng.uniform(990, 1030, n),
        },
        index=idx,
    )
    df["aqi_tomorrow"] = df["aqi"].shift(-1)
    return df


def test_lag_features_use_previous_calendar_day():
    raw = make_data()
    out = add_features(raw)
    assert len(out) > 0
    for day in out.index:
        assert out.loc[day, "aqi_lag1"] == raw.loc[day - ONE_DAY, "aqi"]
        assert out.loc[day, "aqi_lag7"] == raw.loc[day - 7 * ONE_DAY, "aqi"]


def test_target_is_next_days_aqi_and_label_matches_threshold():
    raw = make_data()
    out = add_features(raw)
    for day in out.index:
        assert out.loc[day, "aqi_tomorrow"] == raw.loc[day + ONE_DAY, "aqi"]
    assert (out["bad_tomorrow"] == (out["aqi_tomorrow"] > 50).astype(int)).all()


def test_split_has_no_overlap_and_respects_time_order():
    idx = pd.date_range("2018-01-01", "2025-12-31", freq="D", name="date")
    df = pd.DataFrame({"x": 1}, index=idx)
    train, val, test = split_by_year(df)
    assert train.index.max() < val.index.min()
    assert val.index.max() < test.index.min()
    assert len(train) + len(val) + len(test) == len(df)


def test_incomplete_days_are_dropped_not_filled():
    raw = make_data()
    gap_day = raw.index[100]
    raw.loc[gap_day, "ozone"] = np.nan
    out = add_features(raw)
    assert out[FEATURES].isna().sum().sum() == 0
    assert gap_day not in out.index  # dropped, not filled in
    assert gap_day + ONE_DAY not in out.index  # next day's ozone lag would span the gap
