"""Figures used in the EDA notebook."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

EQUIPMENT_COLORS = {"Dry Van": "#257de0", "Reefer": "#f47230", "Flatbed": "#00b894"}
ACCENT = "#257de0"
MUTED = "#9c9c9c"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT,
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)


def _lane_relative_rpm(train: pd.DataFrame) -> pd.Series:
    rpm = train["posted_rate"] / train["distance"]
    lane_median = rpm.groupby([train["pickup"], train["delivery"], train["equipment"]]).transform("median")
    return rpm / lane_median


def rpm_by_distance(train: pd.DataFrame):
    """Rate per mile falls with distance; equipment sets the level."""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bins = np.arange(0, 3600, 200)
    rpm = train["posted_rate"] / train["distance"]
    for equipment, color in EQUIPMENT_COLORS.items():
        rows = train["equipment"] == equipment
        binned = rpm[rows].groupby(pd.cut(train.loc[rows, "distance"], bins), observed=True).median()
        centers = [interval.mid for interval in binned.index]
        ax.plot(centers, binned.to_numpy(), color=color, marker="o", markersize=4, label=equipment)
        ax.annotate(equipment, (centers[-1], binned.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT_SECONDARY)
    ax.set_title("Median rate per mile by distance")
    ax.set_xlabel("Distance (miles)")
    ax.set_ylabel("$ per mile")
    return fig


def label_noise(train: pd.DataFrame):
    """Posted rate relative to the lane's median: a tight core plus two far-off clusters."""
    rel = _lane_relative_rpm(train)
    fig, ax = plt.subplots(figsize=(7, 3.0))
    edges = np.logspace(np.log10(0.15), np.log10(6), 90)
    counts, _ = np.histogram(rel, bins=edges)
    widths = np.diff(edges)
    far = (edges[:-1] < 0.6) | (edges[1:] > 1.6)
    ax.bar(edges[:-1], counts, width=widths * 0.9, align="edge", color=np.where(far, "#f47230", ACCENT))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.2, 0.5, 1, 2, 5], ["0.2x", "0.5x", "1x", "2x", "5x"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("Posted rate per mile relative to its lane + equipment median")
    ax.set_xlabel("Ratio to lane median (log scale)")
    ax.set_ylabel("Loads (log scale)")
    ax.text(0.2, counts.max() * 0.3, "~1.4% of labels:\n0.17x-0.5x or 2x-5.4x", color=TEXT_SECONDARY, fontsize=8.5)
    return fig


def weight_sign(train: pd.DataFrame):
    """abs(negative weights) has the same distribution as the positive weights."""
    fig, ax = plt.subplots(figsize=(7, 2.8))
    bins = np.linspace(0, 48000, 49)
    positive = train.loc[train["weight"] > 0, "weight"]
    flipped = -train.loc[train["weight"] < 0, "weight"]
    ax.hist(positive, bins=bins, weights=np.full(len(positive), 100 / len(positive)), color=ACCENT, alpha=0.85,
            label=f"positive weights (n={len(positive):,})")
    ax.hist(flipped, bins=bins, weights=np.full(len(flipped), 100 / len(flipped)), histtype="step", color="#f47230",
            linewidth=2, label=f"negative weights, sign flipped (n={len(flipped):,})")
    ax.set_title("Negative weights are sign errors")
    ax.set_xlabel("Weight (lb)")
    ax.set_ylabel("% of group")
    ax.legend(loc="upper left", fontsize=8)
    return fig


def market_signals(train: pd.DataFrame, validation: pd.DataFrame):
    """Weekly rate level vs market_index and quote_signal, as three stacked panels."""
    rel = _lane_relative_rpm(train)
    clean = (rel > 0.6) & (rel < 1.6)
    level = (rel[clean] - 1).groupby(train.loc[clean, "date"]).mean().resample("W").mean() * 100
    both = pd.concat([train, validation])
    market = both.groupby("date")["market_index"].median().resample("W").mean()
    quote = both.groupby("date")["quote_signal"].median().resample("W").mean()
    cutoff = validation["date"].min()

    fig, axes = plt.subplots(3, 1, figsize=(7, 5.0), sharex=True)
    panels = [
        (level, "% vs lane median", "Rate level (labels exist Jan-Oct only)"),
        (market, "market_index", "market_index: smooth swing, does not track the rate level"),
        (quote, "quote_signal", "quote_signal: quarter-end ramps line up with the rate level"),
    ]
    for ax, (series, ylabel, title) in zip(axes, panels):
        ax.plot(series.index, series.to_numpy(), color=ACCENT, marker="o", markersize=2.5)
        ax.axvline(cutoff, color=MUTED, linestyle="--", linewidth=1)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9.5)
    axes[0].text(cutoff, axes[0].get_ylim()[1], "  validation.csv", va="top", color=TEXT_SECONDARY, fontsize=8)
    fig.tight_layout()
    return fig


def day_of_week(train: pd.DataFrame):
    rel = _lane_relative_rpm(train)
    clean = (rel > 0.6) & (rel < 1.6)
    effect = (rel[clean] - 1).groupby(train.loc[clean, "date"].dt.dayofweek).mean() * 100
    effect -= effect.mean()
    fig, ax = plt.subplots(figsize=(5, 2.6))
    ax.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], effect.to_numpy(), color=ACCENT, width=0.6)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_title("Rate vs weekly average, by day of week")
    ax.set_ylabel("%")
    return fig
