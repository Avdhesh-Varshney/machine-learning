"""Feature engineering. Everything here uses inputs only, never posted_rate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

EARTH_RADIUS_MILES = 3958.8


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def quote_level(*frames: pd.DataFrame, window_days: int = 7) -> pd.Series:
    """Market-wide quote level per date.

    The median quote_signal of each day's loads, averaged over that day and the
    six before it. A single day's median is noisy (~200 loads, within-day spread
    0.22), while the real market moves over weeks, so the trailing window keeps
    the trend and drops most of the noise. Trailing only: no future dates used.
    """
    rows = pd.concat([f[["date", "quote_signal"]] for f in frames])
    daily = rows.groupby("date")["quote_signal"].median().asfreq("D")
    return daily.rolling(window_days, min_periods=1).mean()


def build_features(frame: pd.DataFrame, quote_by_day: pd.Series) -> pd.DataFrame:
    out = frame.copy()

    out["haversine_miles"] = haversine_miles(
        out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"]
    )
    out["route_ratio"] = out["distance"] / out["haversine_miles"].clip(lower=1.0)
    out["equipment_code"] = out["equipment"].map(config.EQUIPMENT_CODES)

    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_month"] = out["date"].dt.day
    out["days_to_month_end"] = out["date"].dt.days_in_month - out["date"].dt.day

    out["quote_level_7d"] = out["date"].map(quote_by_day)
    if "quote_signal" in out:
        out["quote_deviation"] = out["quote_signal"] - out["quote_level_7d"]
    return out
