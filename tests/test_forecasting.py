import numpy as np
import pandas as pd
import pytest

from tsforecast import global_models as gm
from tsforecast import local
from tsforecast.data import load, split_at
from tsforecast.metrics import mae, mase, rmse


def synthetic(n_cities=6, years=12, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", periods=years * 12, freq="MS")
    t = np.arange(len(idx))
    cols = {}
    lat = np.linspace(-50, 60, n_cities)
    for k, la in enumerate(lat):
        amp = 2 + abs(la) / 5
        cols[f"c{k}"] = 15 + np.sign(la or 1) * amp * np.sin(2 * np.pi * (t - 3) / 12) + noise * rng.standard_normal(len(t))
    return pd.DataFrame(cols, index=idx), lat


def test_metrics():
    assert mae([1, 2], [2, 4]) == 1.5
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    y_train = np.tile([0.0, 1.0], 12) + np.repeat(np.arange(2), 12)   # seasonal naive error = 1 per step
    assert mase([1, 1], [2, 2], y_train) == pytest.approx(1.0)


def test_local_models_on_perfect_seasonality():
    wide, _ = synthetic()
    y = wide["c0"].to_numpy()
    for fn in (local.seasonal_naive, local.climatology):
        assert np.allclose(fn(y[:-12]), y[-12:])
    assert np.allclose(local.ets(y[:-12], history_years=10), y[-12:], atol=0.2)


def test_split_and_real_data():
    wide, meta = load()
    assert wide.shape == (396, 100) and not wide.isna().any().any()
    assert meta["lat"].between(-90, 90).all()
    train, test = split_at(wide, 2012)
    assert train.index.max() == pd.Timestamp("2011-12-01") and len(test) == 12
    with pytest.raises(ValueError):
        split_at(wide, 2013)


def test_features_do_not_look_ahead():
    wide, lat = synthetic()
    z = wide.to_numpy().copy()
    months = wide.index.month.to_numpy()
    X1 = gm.make_features(z, months, lat, 60, h=3)
    z[60:] = 999.0                                    # change the future
    X2 = gm.make_features(z, months, lat, 60, h=3)
    assert np.array_equal(X1, X2)
    assert X1.shape == (len(lat), gm.LAGS + 7)


def test_target_month_encoding():
    wide, lat = synthetic()
    months = wide.index.month.to_numpy()
    z = wide.to_numpy()
    # origin right after a December: h=1 is January -> sin(0)=0, cos=1
    origin = 24
    assert months[origin - 1] == 12
    f = gm.make_features(z, months, lat, origin, h=1)[0]
    assert f[gm.LAGS + 3] == pytest.approx(0.0) and f[gm.LAGS + 4] == pytest.approx(1.0)
    assert f[gm.LAGS] == pytest.approx(z[origin - 12, 0])   # same month last year


@pytest.mark.parametrize("name", ["Ridge", "LightGBM"])
def test_global_model_learns_shared_seasonality(name):
    wide, lat = synthetic(noise=0.3)
    train, test = wide.iloc[:-12], wide.iloc[-12:]
    preds = gm.forecast_global(train, lat, name)
    assert preds.shape == (12, wide.shape[1])
    assert mae(test.to_numpy(), preds) < 0.6
