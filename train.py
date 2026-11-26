"""Train, validate and predict.

    python train.py

1. Cleans the data and records every data-quality count.
2. Runs expanding-window, out-of-time cross-validation for the submitted blend
   and the alternatives it was compared against.
3. Retrains on all ten months (corrupted labels removed) and writes
   validation_predictions.csv and the predicted_rate column of
   data/december_chart_inputs.csv.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from freight import config
from freight.data import (
    add_coordinates,
    city_coordinates,
    clean_weight,
    equipment_weight_medians,
    load_raw,
    quality_report,
)
from freight.features import build_features, quote_level
from freight.model import LaneMedianBaseline, fit_lgbm, flag_label_noise, metrics, predict_rate

RAW_FEATURES = config.GEO_FEATURES + config.LOAD_FEATURES + config.CALENDAR_FEATURES + [
    "market_index",
    "quote_signal",
]

# name -> (features, train on noise-filtered labels?)
CANDIDATES = {
    "lgbm_raw_features": (RAW_FEATURES, False),
    "full_without_label_filter": (config.FULL_FEATURES, False),
    "full_plus_market_index": (config.FULL_FEATURES + ["market_index"], True),
    "full": (config.FULL_FEATURES, True),
    "market_level": (config.MARKET_LEVEL_FEATURES, True),
}


def blend(full: np.ndarray, market_level: np.ndarray) -> np.ndarray:
    """Submitted prediction: the mean of the two models.

    The full model leans on each load's quote; the market-level model uses only
    the market-wide quote level. When the quote/rate relationship shifts (it did
    in July), the full model overreacts and the average holds up better.
    """
    return (full + market_level) / 2


def prepare():
    train_raw, validation_raw, december_raw = load_raw()
    quality = quality_report(train_raw, validation_raw)

    coords = city_coordinates(train_raw, validation_raw)
    weight_medians = equipment_weight_medians(train_raw)
    quote_by_day = quote_level(train_raw, validation_raw)

    train = build_features(clean_weight(train_raw, weight_medians), quote_by_day)
    validation = build_features(clean_weight(validation_raw, weight_medians), quote_by_day)
    december = build_features(
        clean_weight(add_coordinates(december_raw, coords), weight_medians), quote_by_day
    )
    train["month"] = train["date"].dt.month
    return train, validation, december, december_raw, quality


def cross_validate(train: pd.DataFrame, noisy: np.ndarray) -> dict:
    """Score every candidate on each out-of-time fold.

    The label-noise filter is re-run inside each fold on that fold's training
    rows only. Holdout scores are reported on all holdout rows and on the
    holdout rows the full-data filter marks clean (the corrupted labels cannot
    be predicted by any model, so they hide differences between models).
    """
    results = {name: [] for name in ["lane_median_baseline", *CANDIDATES, "final_blend"]}
    for fold in config.CV_FOLDS:
        fit_rows = train[train["month"] <= fold["train_until_month"]]
        hold_mask = train["month"].isin(fold["holdout_months"]).to_numpy()
        hold = train[hold_mask]
        hold_clean = ~noisy[hold_mask]
        fit_noisy = flag_label_noise(fit_rows, config.FULL_FEATURES)
        label = f"train months 1-{fold['train_until_month']}, holdout {fold['holdout_months']}"

        predictions = {"lane_median_baseline": LaneMedianBaseline().fit(fit_rows).predict(hold)}
        for name, (features, filtered) in CANDIDATES.items():
            rows = fit_rows[~fit_noisy] if filtered else fit_rows
            predictions[name] = predict_rate(fit_lgbm(rows, features), hold, features)
        predictions["final_blend"] = blend(predictions["full"], predictions["market_level"])

        for name, predicted in predictions.items():
            results[name].append(
                {
                    "fold": label,
                    "all_rows": metrics(hold["posted_rate"], predicted),
                    "clean_rows": metrics(hold["posted_rate"][hold_clean], predicted[hold_clean]),
                }
            )
        print(f"  {label}: blend MAE ${results['final_blend'][-1]['all_rows']['mae']:.2f}")

    summary = {}
    for name, folds in results.items():
        summary[name] = {
            "folds": folds,
            "mean_all_rows": {k: float(np.mean([f["all_rows"][k] for f in folds])) for k in folds[0]["all_rows"]},
            "mean_clean_rows": {k: float(np.mean([f["clean_rows"][k] for f in folds])) for k in folds[0]["clean_rows"]},
        }
    return summary


def cold_start_check(train: pd.DataFrame, noisy: np.ndarray, repeats: int = 3) -> dict:
    """validation.csv has 8 cities never seen in training. Simulate that.

    Drop 8 random cities from the training months of the last fold, then
    compare holdout accuracy on loads touching those cities against the rest.
    """
    rng = np.random.default_rng(config.SEED)
    cities = np.array(sorted(set(train["pickup"]) | set(train["delivery"])))
    clean = train[~noisy]
    fit_all = clean[clean["month"] <= 8]
    hold = clean[clean["month"] > 8]
    new_city, seen_city = [], []
    for _ in range(repeats):
        hidden = set(rng.choice(cities, 8, replace=False))
        fit_rows = fit_all[~fit_all["pickup"].isin(hidden) & ~fit_all["delivery"].isin(hidden)]
        predicted = predict_rate(fit_lgbm(fit_rows, config.FULL_FEATURES), hold, config.FULL_FEATURES)
        touches = (hold["pickup"].isin(hidden) | hold["delivery"].isin(hidden)).to_numpy()
        new_city.append(metrics(hold["posted_rate"][touches], predicted[touches]))
        seen_city.append(metrics(hold["posted_rate"][~touches], predicted[~touches]))
    average = lambda runs: {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    return {"loads_with_unseen_city": average(new_city), "loads_with_seen_cities": average(seen_city)}


def random_kfold_reference(train: pd.DataFrame, noisy: np.ndarray) -> dict:
    """What a shuffled 5-fold CV would have reported, for comparison only.

    Shuffling lets the model train on days on both sides of each test day, so it
    measures interpolation, not the two-month-ahead forecast the task asks for.
    """
    from sklearn.model_selection import KFold

    clean = train[~noisy]
    predicted = np.zeros(len(clean))
    folds = KFold(n_splits=5, shuffle=True, random_state=config.SEED)
    for fit_idx, test_idx in folds.split(clean):
        model = fit_lgbm(clean.iloc[fit_idx], config.FULL_FEATURES)
        predicted[test_idx] = predict_rate(model, clean.iloc[test_idx], config.FULL_FEATURES)
    return metrics(clean["posted_rate"], predicted)


def main() -> None:
    started = time.time()
    config.REPORTS_DIR.mkdir(exist_ok=True)

    print("1. Loading and cleaning data")
    train, validation, december, december_raw, quality = prepare()
    noisy = flag_label_noise(train, config.FULL_FEATURES)
    quality["train"]["label_noise_rows"] = int(noisy.sum())
    print(f"   {noisy.sum()} of {len(train):,} training labels flagged as corrupted")

    print("2. Out-of-time cross-validation")
    cv = cross_validate(train, noisy)
    cold_start = cold_start_check(train, noisy)
    shuffled = random_kfold_reference(train, noisy)

    print("3. Retraining on all clean training rows")
    clean = train[~noisy]
    full_model = fit_lgbm(clean, config.FULL_FEATURES)
    market_model = fit_lgbm(clean, config.MARKET_LEVEL_FEATURES)

    validation["predicted_rate"] = blend(
        predict_rate(full_model, validation, config.FULL_FEATURES),
        predict_rate(market_model, validation, config.MARKET_LEVEL_FEATURES),
    ).round(2)
    template = pd.read_csv(config.TEMPLATE_PATH)[["load_id"]]
    submission = template.merge(validation[["load_id", "predicted_rate"]], on="load_id", how="left")
    if len(submission) != len(template) or submission["predicted_rate"].isna().any():
        raise RuntimeError("some template load_ids have no prediction")
    submission.to_csv(config.PREDICTIONS_PATH, index=False)

    december_out = december_raw.copy()
    december_out["date"] = december_out["date"].dt.strftime("%Y-%m-%d")
    december_out["predicted_rate"] = predict_rate(market_model, december, config.MARKET_LEVEL_FEATURES).round(2)
    december_out.to_csv(config.DECEMBER_PATH, index=False)

    importance = pd.Series(
        full_model.booster_.feature_importance("gain"), index=config.FULL_FEATURES
    ).sort_values(ascending=False)

    output = {
        "data_quality": quality,
        "cross_validation": cv,
        "cold_start_check": cold_start,
        "random_kfold_reference_clean_rows": shuffled,
        "feature_importance_gain_share": (importance / importance.sum()).round(4).to_dict(),
        "validation_predictions": {
            "rows": int(len(submission)),
            "min": float(submission["predicted_rate"].min()),
            "median": float(submission["predicted_rate"].median()),
            "max": float(submission["predicted_rate"].max()),
        },
        "december_predictions": december_out[["date", "predicted_rate"]].to_dict("records"),
        "model_params": config.LGBM_PARAMS,
    }
    config.METRICS_PATH.write_text(json.dumps(output, indent=2))

    print("\nOut-of-time CV, mean over 3 folds (all holdout rows | clean holdout rows):")
    for name, result in cv.items():
        a, c = result["mean_all_rows"], result["mean_clean_rows"]
        print(f"  {name:28s} MAE ${a['mae']:7.2f}  RMSE ${a['rmse']:7.2f}  |  MAE ${c['mae']:6.2f}  MAPE {c['mape_pct']:5.2f}%")
    print(f"\nWrote {config.PREDICTIONS_PATH.name} ({len(submission):,} rows) and {config.DECEMBER_PATH.relative_to(config.ROOT)}")
    print(f"Done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
