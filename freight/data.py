"""Loading, cleaning and data-quality checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(config.TRAIN_PATH, parse_dates=["date"])
    validation = pd.read_csv(config.VALIDATION_PATH, parse_dates=["date"])
    december = pd.read_csv(config.DECEMBER_PATH, parse_dates=["date"])
    return train, validation, december


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) per city, built from every file that has coordinates.

    Every city has exactly one coordinate pair across train and validation, so
    the lookup is safe to use for the December rows, which have none.
    """
    parts = []
    for frame in frames:
        for end in ("pickup", "delivery"):
            part = frame[[end, f"{end}_lat", f"{end}_lon"]]
            parts.append(part.set_axis(["city", "lat", "lon"], axis=1))
    coords = pd.concat(parts).drop_duplicates()
    if coords["city"].duplicated().any():
        raise ValueError("a city has more than one coordinate pair")
    return coords.set_index("city")


def add_coordinates(frame: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for end in ("pickup", "delivery"):
        out[f"{end}_lat"] = out[end].map(coords["lat"])
        out[f"{end}_lon"] = out[end].map(coords["lon"])
    if out[["pickup_lat", "delivery_lat"]].isna().any().any():
        raise ValueError("December lane has a city with no known coordinates")
    return out


def clean_weight(frame: pd.DataFrame, equipment_medians: pd.Series) -> pd.DataFrame:
    """Negative weights are sign-flipped, missing weights get the equipment median.

    The absolute values of the negative weights have the same distribution as
    the positive ones (and the same 47,500 lb cap), so the sign is the only
    thing wrong with them.
    """
    out = frame.copy()
    out["weight"] = out["weight"].abs()
    out["weight"] = out["weight"].fillna(out["equipment"].map(equipment_medians))
    return out


def equipment_weight_medians(train: pd.DataFrame) -> pd.Series:
    return train.assign(weight=train["weight"].abs()).groupby("equipment")["weight"].median()


def quality_report(train: pd.DataFrame, validation: pd.DataFrame) -> dict:
    """Counts behind every data-quality decision, written to metrics.json."""
    train_cities = set(train["pickup"]) | set(train["delivery"])
    val_cities = set(validation["pickup"]) | set(validation["delivery"])
    new_cities = sorted(val_cities - train_cities)
    touches_new = ~validation["pickup"].isin(train_cities) | ~validation["delivery"].isin(train_cities)

    report = {}
    for name, frame in (("train", train), ("validation", validation)):
        report[name] = {
            "rows": int(len(frame)),
            "date_min": str(frame["date"].min().date()),
            "date_max": str(frame["date"].max().date()),
            "negative_weight": int((frame["weight"] < 0).sum()),
            "missing_weight": int(frame["weight"].isna().sum()),
            "missing_market_index": int(frame["market_index"].isna().sum()),
            "distance_at_70_floor": int((frame["distance"] == 70).sum()),
            "duplicate_load_id": int(frame["load_id"].duplicated().sum()),
        }
    report["validation"]["cities_not_in_train"] = new_cities
    report["validation"]["rows_with_new_city"] = int(touches_new.sum())
    return report


def rate_per_mile(frame: pd.DataFrame) -> pd.Series:
    return frame["posted_rate"] / frame["distance"]


def log_rpm(frame: pd.DataFrame) -> np.ndarray:
    return np.log(rate_per_mile(frame).to_numpy())
