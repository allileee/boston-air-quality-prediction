from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURES, split_by_year

RESULTS = Path("results")
FIGURES = Path("figures/results")
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

WEATHER = [
    "temperature_2m_max", "temperature_2m_min", "temp_range",
    "precipitation_sum", "wind_speed_10m_max", "wind_sin", "wind_cos",
    "relative_humidity_2m_mean", "surface_pressure_mean",
]
NO_WEATHER = [f for f in FEATURES if f not in WEATHER]

df = pd.read_csv("data/processed/features.csv", parse_dates=["date"], index_col="date")
train, val, test = split_by_year(df)
splits = {"val": val, "test": test}


# ---------- metrics ----------
def class_metrics(y, pred, proba=None):
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba) if proba is not None else np.nan,
    }


def reg_metrics(y, pred):
    return {
        "mae": mean_absolute_error(y, pred),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
    }


def best_threshold(y, proba):
    """Probability cutoff (tried on validation only) that maximizes F1."""
    grid = np.arange(0.2, 0.801, 0.05)
    scores = [f1_score(y, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])


# ---------- model definitions: (builder, settings to try) ----------
LOGISTIC = (
    lambda p: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **p)),
    {"C": [0.01, 0.1, 1.0, 10.0]},
)
GB_CLF = (
    lambda p: HistGradientBoostingClassifier(random_state=0, max_iter=200, **p),
    {"learning_rate": [0.03, 0.1], "max_depth": [3, 5]},
)
RIDGE = (
    lambda p: make_pipeline(StandardScaler(), Ridge(**p)),
    {"alpha": [0.1, 1.0, 10.0, 100.0]},
)
GB_REG = (
    lambda p: HistGradientBoostingRegressor(random_state=0, max_iter=200, **p),
    {"learning_rate": [0.03, 0.1], "max_depth": [3, 5]},
)

CLASSIFIER_RUNS = [
    ("Logistic regression", LOGISTIC, FEATURES),
    ("Gradient boosting", GB_CLF, FEATURES),
    ("Gradient boosting (no weather)", GB_CLF, NO_WEATHER),
]
REGRESSOR_RUNS = [
    ("Ridge regression", RIDGE, FEATURES),
    ("Gradient boosting", GB_REG, FEATURES),
    ("Gradient boosting (no weather)", GB_REG, NO_WEATHER),
]


def fit_classifier(spec, cols):
    make, grid = spec
    best = None
    for params in ParameterGrid(grid):
        model = make(params).fit(train[cols], train["bad_tomorrow"])
        proba = model.predict_proba(val[cols])[:, 1]
        thr = best_threshold(val["bad_tomorrow"], proba)
        score = f1_score(val["bad_tomorrow"], (proba >= thr).astype(int))
        if best is None or score > best["score"]:
            best = {"score": score, "params": params, "threshold": thr, "model": model}
    return best


def fit_regressor(spec, cols):
    make, grid = spec
    best = None
    for params in ParameterGrid(grid):
        model = make(params).fit(train[cols], train["aqi_tomorrow"])
        score = mean_absolute_error(val["aqi_tomorrow"], model.predict(val[cols]))
        if best is None or score < best["score"]:
            best = {"score": score, "params": params, "model": model}
    return best


# ---------- baseline rows (persistence: tomorrow = today) ----------
class_rows, reg_rows = [], []
for split_name, part in splits.items():
    pred = (part["aqi"] > 50).astype(int)
    class_rows.append({"model": "Persistence baseline", "split": split_name, "threshold": np.nan,
                       **class_metrics(part["bad_tomorrow"], pred)})
    reg_rows.append({"model": "Persistence baseline", "split": split_name,
                     **reg_metrics(part["aqi_tomorrow"], part["aqi"])})

# ---------- classification ----------
fitted_clf = {}
for name, spec, cols in CLASSIFIER_RUNS:
    best = fit_classifier(spec, cols)
    fitted_clf[name] = (best, cols)
    print(f"[classifier] {name}: settings={best['params']}, threshold={best['threshold']:.2f}")
    for split_name, part in splits.items():
        proba = best["model"].predict_proba(part[cols])[:, 1]
        pred = (proba >= best["threshold"]).astype(int)
        class_rows.append({"model": name, "split": split_name, "threshold": best["threshold"],
                           **class_metrics(part["bad_tomorrow"], pred, proba)})

# ---------- regression ----------
fitted_reg = {}
for name, spec, cols in REGRESSOR_RUNS:
    best = fit_regressor(spec, cols)
    fitted_reg[name] = (best, cols)
    print(f"[regressor] {name}: settings={best['params']}")
    for split_name, part in splits.items():
        pred = best["model"].predict(part[cols])
        reg_rows.append({"model": name, "split": split_name,
                         **reg_metrics(part["aqi_tomorrow"], pred)})

# ---------- results tables ----------
class_table = pd.DataFrame(class_rows).round(3).sort_values(["split", "model"], ascending=[False, True])
reg_table = pd.DataFrame(reg_rows).round(2).sort_values(["split", "model"], ascending=[False, True])
print("\nClassification (is tomorrow's AQI above 50?)")
print(class_table.to_string(index=False))
print("\nRegression (tomorrow's AQI)")
print(reg_table.to_string(index=False))
class_table.to_csv(RESULTS / "classification.csv", index=False)
reg_table.to_csv(RESULTS / "regression.csv", index=False)

# ---------- pick the best full-feature models using VALIDATION only ----------
full_clf = [n for n in fitted_clf if "no weather" not in n]
full_reg = [n for n in fitted_reg if "no weather" not in n]
best_clf_name = max(full_clf, key=lambda n: fitted_clf[n][0]["score"])
best_reg_name = min(full_reg, key=lambda n: fitted_reg[n][0]["score"])
print(f"\nBest classifier on validation: {best_clf_name}")
print(f"Best regressor on validation: {best_reg_name}")

# ---------- figures for the best models (on the test years) ----------
best_clf, clf_cols = fitted_clf[best_clf_name]
proba = best_clf["model"].predict_proba(test[clf_cols])[:, 1]
pred = (proba >= best_clf["threshold"]).astype(int)

fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay.from_predictions(
    test["bad_tomorrow"], pred, display_labels=["Good", "Moderate or worse"], ax=ax
)
ax.set_title(f"{best_clf_name}: test years (2024-2025)")
fig.tight_layout()
fig.savefig(FIGURES / "confusion_matrix.png", dpi=150)
plt.close(fig)

baseline_pred = (test["aqi"] > 50).astype(int)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, (title, p) in zip(axes, [("Persistence baseline", baseline_pred),
                                 (best_clf_name, pred)]):
    ConfusionMatrixDisplay.from_predictions(
        test["bad_tomorrow"], p,
        display_labels=["Good", "Moderate or worse"],
        ax=ax, colorbar=False,
    )
    ax.set_title(title)
fig.suptitle("Test years (2024-2025): actual vs. predicted for tomorrow")
fig.tight_layout()
fig.savefig(FIGURES / "confusion_matrix_comparison.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, (title, p) in zip(axes, [("Persistence baseline", baseline_pred),
                                 (best_clf_name, pred)]):
    ConfusionMatrixDisplay.from_predictions(
        test["bad_tomorrow"], p,
        display_labels=["Good", "Moderate or worse"],
        normalize="true", values_format=".2f",
        ax=ax, colorbar=False,
    )
    ax.set_title(title)
fig.suptitle("Share of each actual outcome, test years (2024-2025)")
fig.tight_layout()
fig.savefig(FIGURES / "confusion_matrix_comparison_percent.png", dpi=150)
plt.close(fig)


best_reg, reg_cols = fitted_reg[best_reg_name]
reg_pred = best_reg["model"].predict(test[reg_cols])
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(test["aqi_tomorrow"], reg_pred, s=8, alpha=0.5)
lims = [0, max(test["aqi_tomorrow"].max(), reg_pred.max())]
ax.plot(lims, lims, color="red", linestyle="--", label="perfect prediction")
ax.set_xlabel("Actual AQI tomorrow")
ax.set_ylabel("Predicted AQI tomorrow")
ax.set_title(f"{best_reg_name}: test years")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "predicted_vs_actual.png", dpi=150)
plt.close(fig)

# ---------- permutation importance (test years, best classifier) ----------
imp = permutation_importance(
    best_clf["model"], test[clf_cols], test["bad_tomorrow"],
    scoring="roc_auc", n_repeats=10, random_state=0,
)
importance = (
    pd.Series(imp.importances_mean, index=clf_cols).sort_values(ascending=False)
)
importance.round(4).to_csv(RESULTS / "feature_importance.csv", header=["drop_in_roc_auc"])
top = importance.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(top.index, top.values)
ax.set_xlabel("Drop in ROC AUC when the feature is shuffled")
ax.set_title(f"Feature importance: {best_clf_name}")
fig.tight_layout()
fig.savefig(FIGURES / "feature_importance.png", dpi=150)
plt.close(fig)

print("\nTop features:")
print(importance.head(10).round(4).to_string())
print("\nSaved: results/classification.csv, results/regression.csv, results/feature_importance.csv")
print("Saved figures: confusion_matrix.png, confusion_matrix_comparison.png, confusion_matrix_comparison_percent.png, predicted_vs_actual.png, feature_importance.png")