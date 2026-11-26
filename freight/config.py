"""Paths, feature lists and model settings shared by the pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"
PREDICTIONS_PATH = ROOT / "validation_predictions.csv"
METRICS_PATH = REPORTS_DIR / "metrics.json"

SEED = 42

EQUIPMENT_CODES = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}

# A posted rate whose rate-per-mile is more than 1.6x away (either way) from
# what an out-of-fold model expects is treated as a corrupted label. The clean
# rows sit within roughly 0.8x-1.25x, the corrupted ones at 0.17x-0.5x or 2x-5.4x,
# so any cut-off inside that gap gives the same result.
LABEL_NOISE_FACTOR = 1.6

GEO_FEATURES = [
    "distance",
    "haversine_miles",
    "route_ratio",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
]
LOAD_FEATURES = ["weight", "equipment_code"]
CALENDAR_FEATURES = ["day_of_week", "day_of_month", "days_to_month_end"]

# Full model: everything available per load.
FULL_FEATURES = GEO_FEATURES + LOAD_FEATURES + CALENDAR_FEATURES + ["quote_level_7d", "quote_deviation"]

# Market-level model: no load-level quote, only the market-wide quote level for
# the date. The December chart rows have no quote_signal, so this model draws
# the chart (its quote level comes from validation.csv, same dates). The
# submission for validation.csv is the mean of both models (see train.blend).
MARKET_LEVEL_FEATURES = GEO_FEATURES + LOAD_FEATURES + CALENDAR_FEATURES + ["quote_level_7d"]

LGBM_PARAMS = {
    "objective": "regression",
    "n_estimators": 2000,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": SEED,
    "verbose": -1,
    "n_jobs": -1,
}

# Expanding-window, out-of-time folds. Each holdout is two months, the same
# horizon as validation.csv (Nov-Dec after training through Oct).
CV_FOLDS = [
    {"train_until_month": 6, "holdout_months": [7, 8]},
    {"train_until_month": 7, "holdout_months": [8, 9]},
    {"train_until_month": 8, "holdout_months": [9, 10]},
]
