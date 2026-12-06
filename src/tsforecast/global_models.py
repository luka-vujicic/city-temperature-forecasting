"""
One model trained on all cities at once ("global").

Direct multi-horizon setup: every training example is (city, origin, horizon h).
Features: the 24 months before the origin, standardised per city so cities with different
climates share one scale; the same calendar month one and two years before the target
(aligned per horizon - without them a model pooled over horizons can't tell which lag matters);
the horizon; sin/cos of the target month; the city's latitude.
The target is the standardised temperature h months after the origin.
"""

import numpy as np

H, M, LAGS = 12, 12, 24


def _scaler(train_wide):
    mu = train_wide.mean(axis=0).to_numpy()
    sd = train_wide.std(axis=0).to_numpy()
    return mu, np.where(sd < 1e-6, 1.0, sd)


def make_features(z, months, lat, origin_idx, h):
    """
    z: standardised array (time x cities); months: calendar month (1..12) per row;
    lat: latitude per city. Uses only rows < origin_idx (no look-ahead).
    Returns X of shape (cities, LAGS + 7).
    """
    window = z[origin_idx - LAGS:origin_idx].T                      # cities x LAGS
    same_month_1y = z[origin_idx - 12 + h - 1]                      # h <= 12, so always observed
    same_month_2y = z[origin_idx - 24 + h - 1]
    target_month = months[origin_idx - 1] % 12 + 1 + (h - 1)
    angle = 2 * np.pi * ((target_month - 1) % 12) / 12
    n = z.shape[1]
    extra = np.column_stack([same_month_1y, same_month_2y, np.full(n, h), np.full(n, np.sin(angle)),
                             np.full(n, np.cos(angle)), lat / 90.0, np.abs(lat) / 90.0])
    return np.hstack([window, extra])


def training_set(z, months, lat, stride=1):
    xs, ys = [], []
    for origin in range(LAGS, len(z) - H + 1, stride):
        for h in range(1, H + 1):
            xs.append(make_features(z, months, lat, origin, h))
            ys.append(z[origin + h - 1])
    return np.vstack(xs), np.concatenate(ys)


def build_model(name, seed=0):
    if name == "Ridge":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=1.0)
    if name == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
    if name == "MLP":
        from sklearn.neural_network import MLPRegressor
        return MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=300, early_stopping=True,
                            random_state=seed)
    raise ValueError(name)


GLOBAL_MODELS = ["Ridge", "LightGBM", "MLP"]


def forecast_global(train_wide, lat, name, seed=0):
    """Fits one model on all cities' history and returns forecasts (12 x cities) for the next year."""
    mu, sd = _scaler(train_wide)
    z = (train_wide.to_numpy() - mu) / sd
    months = train_wide.index.month.to_numpy()
    X, y = training_set(z, months, np.asarray(lat, float))
    model = build_model(name, seed).fit(X, y)
    preds = np.vstack([model.predict(make_features(z, months, np.asarray(lat, float), len(z), h))
                       for h in range(1, H + 1)])
    return preds * sd + mu
