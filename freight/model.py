"""Models, the label-noise filter and evaluation metrics.

Every model predicts log(rate per mile); the rate is exp(prediction) * distance.
Rate per mile removes most of the distance scale, and the log keeps the
loss proportional, so a $50 miss on a $600 load counts more than on a $6,000 one.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from . import config
from .data import log_rpm


def fit_lgbm(frame: pd.DataFrame, features: list[str], params: dict | None = None) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(**(params or config.LGBM_PARAMS))
    model.fit(frame[features], log_rpm(frame))
    return model


def predict_rate(model: lgb.LGBMRegressor, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    return np.exp(model.predict(frame[features])) * frame["distance"].to_numpy()


def flag_label_noise(frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    """True for rows whose posted_rate is far from an out-of-fold prediction.

    Out-of-fold means each row is judged by a model that never saw it, so a
    corrupted label cannot vouch for itself.
    """
    params = {**config.LGBM_PARAMS, "n_estimators": 400, "learning_rate": 0.05}
    residual = np.zeros(len(frame))
    folds = KFold(n_splits=5, shuffle=True, random_state=config.SEED)
    for fit_idx, check_idx in folds.split(frame):
        model = fit_lgbm(frame.iloc[fit_idx], features, params)
        check = frame.iloc[check_idx]
        residual[check_idx] = log_rpm(check) - model.predict(check[features])
    return np.abs(residual) > np.log(config.LABEL_NOISE_FACTOR)


class LaneMedianBaseline:
    """Median rate per mile for the lane and equipment, falling back to equipment."""

    def fit(self, frame: pd.DataFrame) -> "LaneMedianBaseline":
        rpm = frame["posted_rate"] / frame["distance"]
        self.by_lane = rpm.groupby([frame["pickup"], frame["delivery"], frame["equipment"]]).median()
        self.by_equipment = rpm.groupby(frame["equipment"]).median()
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_frame(frame[["pickup", "delivery", "equipment"]])
        rpm = pd.Series(self.by_lane.reindex(keys).to_numpy(), index=frame.index)
        rpm = rpm.fillna(frame["equipment"].map(self.by_equipment))
        return rpm.to_numpy() * frame["distance"].to_numpy()


def metrics(actual, predicted) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    pct = np.abs(error) / actual
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape_pct": float(np.mean(pct) * 100),
        "median_ape_pct": float(np.median(pct) * 100),
        "within_5pct": float(np.mean(pct <= 0.05) * 100),
        "rows": int(len(actual)),
    }
