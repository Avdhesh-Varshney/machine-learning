# Freight Rate Prediction

Predicts `posted_rate` for 12,000 freight loads in November-December 2025, using labelled loads from January-October 2025.

**Report:** [`reports/Freight_Rate_Report.pdf`](reports/Freight_Rate_Report.pdf) · **EDA:** [`notebooks/eda.ipynb`](notebooks/eda.ipynb) · **Predictions:** [`validation_predictions.csv`](validation_predictions.csv)

## Results

Out-of-time cross-validation: 3 expanding-window folds, each scoring the two months after its training window. Numbers are means over the folds.

| Model | MAE (all holdout loads) | MAE (clean labels) | MAPE (clean labels) |
|---|---|---|---|
| Lane + equipment median rate per mile | $162.54 | $110.40 | 4.68% |
| LightGBM on the raw columns | $140.85 | $88.52 | 4.09% |
| **Submitted model** | **$96.79** | **$43.97** | **2.02%** |

"Clean labels" leaves out the ~1.4% of loads whose `posted_rate` is off by 2-5x (see below). Every number in the report is
written by `train.py` to `reports/metrics.json`.

## How to run

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train.py        # CV, final training, writes both prediction files (~90 s)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`train.py` writes:
- `validation_predictions.csv` with `load_id,predicted_rate` for all 12,000 loads
- the `predicted_rate` column of `data/december_chart_inputs.csv`
- `reports/metrics.json` with data-quality counts, per-fold CV scores, the cold-start check and feature importance

To re-run the notebook: `pip install jupyter`, then open `notebooks/eda.ipynb`.

## Approach

**Validation.** The task is a two-month-ahead forecast, so the folds respect time: train on months 1-6 and score 7-8,
train on 1-7 and score 8-9, train on 1-8 and score 9-10. A shuffled K-fold on the same model reports a ~41% lower MAE,
because it lets the model see days on both sides of each test day.

**Data quality.**
- 677 training labels (1.4%) have a rate per mile 0.17x-0.5x or 2x-5.4x their lane's median, with a clear gap to the normal 0.8x-1.25x
  range. An out-of-fold model flags them and they are left out of training. They are kept in every holdout score.
- Negative weights (0.6% train, 1.2% validation) are sign errors: their absolute values match the positive-weight distribution.
  Fixed with `abs()`. Missing weights get the equipment median.
- 8 cities (12% of validation loads) never appear in training. The model uses coordinates instead of city or lane IDs, and a
  cold-start check (hide 8 cities, refit) shows these loads are only slightly worse.
- `market_index` is not used. It follows a smooth curve unrelated to the rate level, and adding it raises out-of-time MAE by $16.

**Model.** LightGBM on `log(rate per mile)` with distance, coordinates, equipment, weight, calendar features and a trailing
7-day market quote level. The submission averages two models: one also uses each load's quote, the other only the market quote level.
The average holds up better when the quote/rate relationship shifts. The December chart rows have no quote, so the
market-level model draws the chart.

## Layout

```
freight/
  config.py      paths, feature lists, model parameters, CV folds
  data.py        loading, cleaning, city coordinates, data-quality counts
  features.py    feature engineering (inputs only, never the target)
  model.py       LightGBM fit/predict, label-noise filter, baseline, metrics
  plots.py       figures used in the EDA notebook
train.py         end-to-end pipeline
score.py         provided scorer (unchanged)
notebooks/eda.ipynb
reports/         Freight_Rate_Report.pdf, metrics.json
scorer_results/candidate_december.png
```
