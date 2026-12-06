"""Rolling-origin evaluation of local and global models."""

import numpy as np
import pandas as pd

from .data import split_at
from .global_models import GLOBAL_MODELS, forecast_global
from .local import LOCAL_MODELS
from .metrics import mae, mase, rmse


def forecasts_for_year(wide, meta, year, local=LOCAL_MODELS, global_=GLOBAL_MODELS):
    """{model: array (12 x cities)} for one forecast origin."""
    train, _ = split_at(wide, year)
    out = {}
    for name, fn in local.items():
        out[name] = np.column_stack([fn(train[c].to_numpy()) for c in wide.columns])
    for name in global_:
        out[f"Global {name}"] = forecast_global(train, meta["lat"].to_numpy(), name)
    return out


def score(wide, year, preds):
    """Long table: one row per (model, city) with MAE / RMSE / MASE."""
    train, test = split_at(wide, year)
    rows = []
    for model, F in preds.items():
        for j, city in enumerate(wide.columns):
            y = test[city].to_numpy()
            rows.append({"year": year, "model": model, "city": city, "MAE": mae(y, F[:, j]),
                         "RMSE": rmse(y, F[:, j]), "MASE": mase(y, F[:, j], train[city].to_numpy())})
    return pd.DataFrame(rows)


def add_combination(preds, members, name):
    preds[name] = np.mean([preds[m] for m in members], axis=0)
    return preds
