import numpy as np


def mae(y, f):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))))


def rmse(y, f):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2)))


def mase(y, f, y_train, m=12):
    """MAE scaled by the in-sample MAE of the seasonal naive forecast (< 1 = better than seasonal naive)."""
    y_train = np.asarray(y_train, dtype=float)
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    return mae(y, f) / scale
