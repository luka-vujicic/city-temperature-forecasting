"""Per-city ("local") models: each series is fitted on its own history only."""

import warnings

import numpy as np

H, M = 12, 12


def seasonal_naive(y, h=H):
    """Repeat the last observed year."""
    return np.asarray(y, float)[-M:][:h]


def climatology(y, h=H, years=10):
    """Average of each calendar month over the last `years` years (assumes y ends in December)."""
    last = np.asarray(y, float)[-years * M:].reshape(years, M)
    return last.mean(axis=0)[:h]


def ets(y, h=H, history_years=20):
    """Holt-Winters: additive damped trend + additive seasonality (statsmodels)."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = np.asarray(y, float)[-history_years * M:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=M).fit()
    return fit.forecast(h)


def sarima_airline(y, h=H, history_years=20):
    """SARIMA(0,1,1)(0,1,1)12, the classic 'airline' model."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = np.asarray(y, float)[-history_years * M:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, M)).fit(disp=False)
    return fit.forecast(h)


LOCAL_MODELS = {
    "Seasonal naive": seasonal_naive,
    "Climatology (10-yr monthly mean)": climatology,
    "ETS (damped trend, additive season)": ets,
    "SARIMA (0,1,1)(0,1,1)12": sarima_airline,
}
