# Predicting Tomorrow's Air Quality in Boston

**Presentation video:**

This project explores if pollutant levels, recent air quality history, weather, and the time of year can predict what tomorrow's AQI will be and if tomorrow's air quality in Boston will be **Moderate or worse** (AQI above 50). A full data science pipeline (data collection, cleaning, feature extraction, visualization, and model training) was performed. Model success a baseline score based on the assumption that tomorrow's conditions will the same as today's.

## Table of Contents

1. [How to build and run](#how-to-build-and-run)
2. [Supported environment](#supported-environment)
3. [Testing](#testing)
4. [Project goals](#project-goals)
5. [Data](#data)
6. [Data processing](#data-processing)
7. [Visualizations](#visualizations)
8. [Modeling](#modeling)
9. [Results](#results)
10. [Limitations and future work](#limitations-and-future-work)
11. [Repository layout](#repository-layout)

## How to build and run

Requirements: Python 3 and `make` (see [Supported environment](#supported-environment)). All commands run from the repository root.

```bash
git clone https://github.com/allileee/boston-air-quality-prediction.git
cd boston-air-quality-prediction

make install   # create a virtual environment and install dependencies
make all       # download data, clean it, build features, run the baseline, train models, make figures
```

`make all` runs the stages below in order. Each can also be run on its own:

| Command | What it does |
|---|---|
| `make install` | Installs the packages in `requirements.txt` |
| `make data` | Downloads EPA and weather data, cleans it, and builds `data/processed/dataset.csv` |
| `make features` | Builds `data/processed/features.csv` |
| `make baseline` | Scores the persistence baseline (`results/baseline.csv`) |
| `make plots` | Makes the exploratory figures (`figures/data/`) |
| `make train` | Trains and evaluates the models (`results/*.csv`, `figures/results/`) |


**Without `make`** (for example on Windows without Git Bash), run the scripts directly from the repository root with the virtual environment active:

```bash
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python src/download_epa.py
python src/download_aqi.py
python src/download_weather.py
python src/clean.py
python src/combine.py
python src/features.py
python src/plots.py
python src/baseline.py
python src/train.py
```

Notes:
- The download scripts skip files that already exist in `data/raw/`, so rerunning is fast and works offline once the raw files are present.
- EPA's file server is occasionally unreliable. If a download fails, retry later or from another network.
- The year range (2018-2025) is set in one place, `src/config.py`.

## Supported environment

- Developed and run on Windows with Python 3.14.
- Dependencies are listed in `requirements.txt`: pandas, requests, matplotlib, scikit-learn, plotly, and pytest.
- An internet connection is needed the first time to download the data (EPA AirData and Open-Meteo).

## Testing

```bash
make test        # or: python -m pytest
```

The tests use small synthetic data, so they run in seconds and need no downloads. They check the pieces most likely to silently break the results:

- lag features use the previous calendar day's value (`test_lag_features_use_previous_calendar_day`)
- the target `aqi_tomorrow` is the next day's AQI, and `bad_tomorrow` matches the 50 threshold (`test_target_is_next_days_aqi_and_label_matches_threshold`)
- the train/validation/test split has no overlapping dates and respects time order (`test_split_has_no_overlap_and_respects_time_order`)
- days with missing readings are dropped, not filled in, so the feature table has no missing values (`test_incomplete_days_are_dropped_not_filled`)

A GitHub Actions workflow (`.github/workflows/test.yml`) installs the dependencies and runs the tests on every push.


## Project goals

1. **Classification goal:** predict whether tomorrow's daily AQI in Boston (Suffolk County) will be above 50 ("Moderate or worse"), and beat a persistence baseline on held-out data, measured mainly by F1 score.
2. **Regression goal:** predict tomorrow's numeric AQI, and beat the persistence baseline on mean absolute error (MAE).
3. **Analysis goal:** find out which features matter, and whether weather adds anything beyond pollutants and recent air quality history.

The **persistence baseline** is the rule "tomorrow will be like today", so it predicts a bad day if today's AQI is above 50, and uses today's AQI as the numeric forecast.

## Data

| Data | Source | Details |
|---|---|---|
| Daily pollutant concentrations: PM2.5, ozone, NO2, CO | [EPA AirData](https://aqs.epa.gov/aqsweb/airdata/download_files.html) pre-generated daily files | Suffolk County, MA (state code 25, county code 025), 2018-2025 |
| Daily AQI and the pollutant that defined it | EPA AirData "daily AQI by county" files | Suffolk County, MA, 2018-2025 |
| Daily weather: temperature, precipitation, wind, humidity, pressure | [Open-Meteo](https://open-meteo.com/) historical archive API | Boston coordinates (42.36, -71.06), 2018-2025 |

Pollutant data comes from several monitors in the county. In 2024, for example, PM2.5 was reported by five sites, NO2 by three, CO by two, and ozone by one. Collection scripts save the Suffolk County rows unchanged to `data/raw/`.

The "defining parameter" is the pollutant responsible for each day's value. Across the 2922 days with an AQI value, PM2.5 set the AQI on 72.3% of days and ozone on 24.1%, with NO2 on 3.5%. Meanwhile, PM10 defined only 0.1% of days and CO defined 0.0% of days. More details are printed by `src/eda.py`. 

## Data processing

All steps are in `src/` and run in this order:

1. **Collection** (`download_epa.py`, `download_aqi.py`, `download_weather.py`): download the EPA zip files and the weather API response, keep Suffolk County, and save CSVs to `data/raw/`.
2. **Cleaning** (`clean.py`): for each year and pollutant, averages multiple monitors into one daily value. Readings are averaged within each site first and then across sites, so a site with several monitors does not count extra. PM2.5 uses the daily mean. Ozone, NO2, and CO use the daily maximum value. CO uses only the 8-hour standard, to avoid counting the same day twice. The daily AQI is joined by date.
3. **Combining** (`combine.py`): stack all years, join the weather data by date, and reindex to one row per calendar day so that every "previous day" is truly the previous day. The target `aqi_tomorrow` is the next day's AQI, computed once on the full table so that December 31 correctly points to January 1.
4. **Feature extraction** (`features.py`):
   - lags of AQI (1, 3, and 7 days) and of PM2.5, ozone, and NO2 (1 day)
   - 7-day rolling averages of AQI, PM2.5, and ozone
   - calendar features: month, day of week, and sine/cosine of the day of year, so that December and January are treated as neighbors
   - wind direction as sine and cosine, because direction is circular
   - temperature range
   - the classification label `bad_tomorrow` (AQI above 50)
5. **Handling missing data:** no values are filled in or invented. Days with a missing feature or target are dropped after the features are computed, so lags and rolling windows always refer to real calendar days. The largest gap is in ozone (about 90 days across the period, mostly April-May 2022). Overall, across the years (2018-2025), 2781 days are kept and 141 days are dropped. 

**Train / validation / test split (by time, not at random):** train on 2018-2022, tune on 2023, and report final results on 2024-2025. A random split would leak information from neighboring days, which are nearly identical. The test set contains 713 days, of which 158 (about 22%) were Moderate or worse.

## Visualizations

## Exploratory figures (`figures/data/`):

| Figure | What it shows |
|---|---|
| ![AQI over time](figures/data/aqi_timeseries.png) | Daily AQI with the threshold of 50 |
| ![Bad days by month](figures/data/bad_days_by_month.png) | Seasonality of Moderate-or-worse days |
| ![Bad days by year](figures/data/bad_days_by_year.png) | Share of Moderate-or-worse days in each year |
| ![Defining pollutant](figures/data/defining_parameter.png) | Which pollutant set the daily AQI |
| ![Correlations](figures/data/correlation_heatmap.png) | Correlations between pollutants, weather, and AQI |
| ![Missing days by year](figures/data/missing_by_year.png) | Number of missing pollutant readings in each year|

**Notes:**
- **More bad days in winter and summer.** This may be because increased demand for heating in homes and cars during the winter increases fossil fuel usage. In the summer, there is more ground-level ozone and pollutants from wildfire smoke.
- **PM2.5 is most defining parameter.** It also the variable with the greatest correlation to AQI.
- **Number of moderate/worse days has decreased over the years**


## Result figures (`figures/results/`):

| Figure | What it shows |
|---|---|
| ![Confusion matrices (day count)](figures/results/confusion_matrix_comparison.png) | Persistence vs. logistic regression on the test years by day count|
| ![Confusion matrices (percentage)](figures/results/confusion_matrix_comparison_percent.png) | Persistence vs. logistic regression on the test years with percentages|
| ![Predicted vs actual](figures/results/predicted_vs_actual.png) | Predicted vs. actual AQI for the regression model |
| ![Feature importance](figures/results/feature_importance.png) | Features that the classifier relies on most |

**Notes:**
- **AQI and day of the year** are the most important features for prediction.
- **Logistic regression compared to baseline:** The logistic regression model decreases the number of false positives, but increases the number of false negatives while also catching more true negatives than the persistance baseline.


## Modeling

All models predict from information available on the day before the target day. Models are fit on the training years, their settings are chosen on the 2023 validation year, and the test years are used only to report results.

| Task | Models |
|---|---|
| Classification: will tomorrow's AQI exceed 50? | Logistic regression (with feature scaling); gradient boosting (`HistGradientBoostingClassifier`) |
| Regression: tomorrow's AQI value | Ridge regression (with feature scaling); gradient boosting (`HistGradientBoostingRegressor`) |
| Ablation | Gradient boosting trained without the weather features |

- **Persistence baseline:** the "tomorrow equals today" rule described above, scored on the same days as the models.
- **Tuning:** a small grid of settings is tried for each model (regularization strength for logistic and ridge regression; learning rate and tree depth for gradient boosting). Classifiers also get a probability cutoff chosen on the validation year to maximize F1.
- **Selected settings:** logistic regression `C=10` with cutoff 0.30; gradient boosting classifier learning rate 0.03, depth 5, cutoff 0.35; ridge `alpha=10`; gradient boosting regressor learning rate 0.03, depth 3.
- **Metrics:** F1, precision, recall, and ROC AUC for classification; MAE and RMSE for regression. Accuracy is reported but not used as a headline metric, because always predicting "Good" already scores about 78% on the test years.
- **Feature importance:** permutation importance (how much ROC AUC drops when one feature's values are shuffled).

## Results

All numbers below are on the **test years (2024-2025)**, where 22% of days were Moderate or worse. Each model is compared with the baseline on the same days.

### Classification: is tomorrow's AQI above 50?

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Persistence baseline | 0.808 | 0.566 | 0.570 | 0.568 | n/a |
| Logistic regression | 0.767 | 0.483 | 0.722 | 0.579 | 0.838 |
| Gradient boosting | 0.794 | 0.525 | 0.741 | **0.614** | 0.838 |
| Gradient boosting (no weather) | 0.773 | 0.491 | 0.703 | 0.578 | 0.792 |

### Regression: tomorrow's AQI

| Model | MAE | RMSE |
|---|---|---|
| Persistence baseline | 8.66 | 11.64 |
| Ridge regression | **8.14** | **10.34** |
| Gradient boosting | 8.55 | 10.78 |
| Gradient boosting (no weather) | 8.86 | 11.09 |

Validation-year (2023) results, which were used to choose settings and models:

| Model | F1 | ROC AUC | MAE | RMSE |
|---|---|---|---|---|
| Persistence baseline | 0.616 | n/a | 10.42 | 13.89 |
| Logistic regression | 0.658 | 0.779 | n/a | n/a |
| Gradient boosting | 0.624 | 0.753 | 9.36 | 11.96 |
| Gradient boosting (no weather) | 0.639 | 0.757 | 9.89 | 12.43 |
| Ridge regression | n/a | n/a | 9.45 | 12.04 |

### What the results show

- **The models beat persistence, but the improvement is modest.** On the test years, the classifiers catch 72-74% of bad days, compared with 57% for persistence. In the confusion matrices, logistic regression catches 114 of the 158 bad days versus 90 for persistence, at the cost of more false alarms (122 versus 69). F1 rises from 0.568 to 0.579 for logistic regression and to 0.614 for gradient boosting.
- **Accuracy is higher for persistence (0.808).** This is expected: catching more bad days means more false alarms, and most days are good. Accuracy rewards the common class, so F1 and recall are the more informative measures here.
- **For the numeric forecast,** ridge regression improves MAE by about 0.5 AQI points (8.14 versus 8.66) and RMSE by about 11% (10.34 versus 11.64). The larger gain in RMSE than MAE suggests the models mainly reduce the large misses.
- **Model choice by validation:** logistic regression (classification) and gradient boosting (regression) were selected on the validation year. On the test years, gradient boosting scored best for classification and ridge for regression. Selecting on test performance would be a form of leakage, so the table reports all models, and the differences between the top models are small.
- **Weather features help modestly.** Removing weather data lowered classification test F1 (0.614 to 0.578), but raised regression test MAE (8.55 to 8.86). On the validation year the no-weather classifier scored slightly better. The evidence is mixed for classification and more consistent for regression.
- **Most important features:** today's AQI, the seasonal feature `doy_cos`, and the 7-day AQI average, followed by smaller contributions from `doy_sin`, wind speed, PM2.5, and humidity. In other words, the models mostly use how bad the air is now and recently, and the time of year. Related features share credit with each other, so individual importances should not be over-interpreted.

## Limitations and future work

- **The improvement over persistence is small, and the test set is limited.** There are only 158 bad days in the test years, so differences of a few hundredths in F1 are within noise.
- **Class balance changes over time.** The share of bad days is lower in the test years than in earlier years (see `figures/data/bad_days_by_year.png`), so scores are not directly comparable across splits. Models are always compared with the baseline on the same split. The cause of the decline was not investigated.
- **Unequal comparison with the baseline.** The models use a cutoff tuned on validation, while persistence uses a fixed AQI cutoff of 50. A persistence rule with a tuned cutoff would be a stricter baseline.
- **Single validation year.** Settings and cutoffs are chosen on 2023 alone, which makes those choices noisy. Cross-validation over several years would be more reliable.
- **Missing data.** Days with missing readings were dropped, not imputed, to avoid inventing data. Ozone comes from a single monitor, and some of its gaps (notably April-May 2022) remove consecutive days from training.
- **Weather inputs are observed weather for today,** not forecasts for tomorrow. Adding a weather forecast would be a natural next step.
- **Rare events.** Events such as wildfire smoke episodes cause spikes that the models are unlikely to predict from today's data.
- **Possible extensions:** other cities, more pollutants (PM10 defined almost no days here), longer histories, other model families (for example random forests or XGBoost), and predicting a higher threshold such as AQI above 100.

## Repository layout

```
.
├── Makefile                 # build and run commands
├── README.md                # this report
├── requirements.txt
├── .github/workflows/       # runs the tests on every push
├── data/
│   ├── raw/                 # downloaded EPA and weather files
│   └── processed/           # daily tables, dataset.csv, features.csv
├── figures/
│   ├── data/                # exploratory figures
│   └── results/             # model result figures
├── results/                 # metrics tables (baseline, classification, regression, feature importance)
├── src/
│   ├── config.py            # year range
│   ├── download_epa.py      # pollutant files
│   ├── download_aqi.py      # daily AQI by county
│   ├── download_weather.py  # Open-Meteo weather
│   ├── clean.py             # daily pollutant table per year
│   ├── combine.py           # all years + weather + target
│   ├── features.py          # feature engineering and the time split
│   ├── baseline.py          # persistence baseline
│   ├── train.py             # models, tuning, evaluation, result figures
│   ├── eda.py               # summary statistics
│   ├── check_gaps.py        # missing ozone days by month and year
│   ├── check_sites.py       # lists site numbers for each pollutant by year
│   └── plots.py             # exploratory figures
└── tests/                   
    └── test_features.py     # pytest tests
```

## Acknowledgments

Air quality data: U.S. Environmental Protection Agency, Air Quality System (AirData)
Weather data: [Open-Meteo](https://open-meteo.com/)