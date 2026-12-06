# Forecasting Monthly Temperatures for 100 Cities: Local vs. Global Models

![tests](https://github.com/luka-vujicic/city-temperature-forecasting/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Twelve-month-ahead forecasts of monthly average temperature for **100 major cities** (1980–2012, Berkeley Earth),
comparing per-city statistical models with **global** machine-learning models trained on all cities at once.
Models are chosen on validation years and judged on separate test years.

This is the same evaluation design I used for retail demand (Walmart M5 data) in my *Time Series Analysis* course:
seasonal-naive baseline, ETS and SARIMA per series, global LightGBM / ridge / neural nets with lag features,
MASE, validation vs. test windows and combinations. Here it's applied to a new problem and dataset.

![MASE by model](docs/mase_by_model.png)

## Result: the simplest model wins

| Model | Type | val MASE | **test MASE** | test MAE (°C) |
|---|---|---:|---:|---:|
| Climatology: mean of each calendar month over the last 10 years | local | 0.721 | **0.798** | 0.85 |
| Combination: average of the top-3 on validation | combination | 0.721 | 0.802 | 0.86 |
| ETS: damped additive trend + additive season | local | 0.732 | 0.827 | 0.88 |
| SARIMA (0,1,1)(0,1,1)₁₂ ("airline") | local | 0.749 | 0.843 | 0.90 |
| Global LightGBM | global | 0.825 | 0.904 | 0.96 |
| Global MLP | global | 0.827 | 0.905 | 0.96 |
| Global ridge regression | global | 0.882 | 0.966 | 1.03 |
| Seasonal naive (repeat last year) | local | 1.030 | 1.101 | 1.16 |

Validation: forecasts made from January 2007, 2008, 2009. Test: 2010, 2011, 2012. Mean over 100 cities × 3 years.
MASE < 1 means better than the seasonal-naive forecast's in-sample error. Full tables: [docs/results.md](docs/results.md).

**What I take from it**

- **A year ahead, the weather is noise.** Averaging ten years per calendar month (climatology) removes that
  noise; repeating last year (seasonal naive) copies it, which is why it's the worst model.
- **The global ML models lose to every local model except seasonal naive**, even with per-city scaling, latitude and calendar features. They
  learn from the last 24 months, which mostly carry year-specific anomalies. They were clearly better than seasonal
  naive (0.90 vs. 1.10), but not better than a well-chosen simple baseline.
- **Model selection was stable:** the validation ranking predicted the test ranking almost perfectly (only places
  1 and 2 swap). Climatology was the best single model in 37 of 100 cities, ETS in 27.
- The pattern holds in every climate zone (tropics 0.79, subtropics 0.81, mid/high latitudes 0.79 test MASE for climatology).

![example forecasts](docs/example_forecasts.png)

## One bug worth mentioning

My first global feature set used only the last 24 months plus the target month as sin/cos. Ridge regression then
predicted *the mean for every city*. A linear model pooled over all 12 horizons can't pick "the value 12 months
before the target", because that lag sits at a different position for each horizon. Adding the same calendar month
one and two years earlier, aligned per horizon, fixed it. A test now checks that features never look past the forecast origin.

## Run it

```bash
pip install -r requirements.txt
python scripts/run_benchmark.py      # ~20 min on 2 cores (SARIMA and the MLP dominate); caches forecasts
pytest                               # 7 tests
```

```
src/tsforecast/
  data.py           loading, train/test split at a forecast origin
  local.py          seasonal naive, climatology, ETS, SARIMA (statsmodels)
  global_models.py  direct multi-horizon features + Ridge / LightGBM / MLP trained on all cities
  evaluate.py       forecasts per origin, scoring, combinations
  metrics.py        MAE, RMSE, MASE
scripts/prepare_data.py   builds data/*.csv from the original Berkeley Earth file
```

## Data

`data/city_temperatures.csv`: monthly average land temperature for the 100 cities in Berkeley Earth's
*GlobalLandTemperaturesByMajorCity* (via the
[Kaggle release](https://www.kaggle.com/datasets/berkeleyearth/climate-change-earth-surface-temperature-data)),
1980–2012, no missing values. Berkeley Earth data is licensed CC BY-NC-SA 4.0; this subset is redistributed under
the same terms.

## License

Code: MIT, see [LICENSE](LICENSE). Data: CC BY-NC-SA 4.0 (Berkeley Earth).
