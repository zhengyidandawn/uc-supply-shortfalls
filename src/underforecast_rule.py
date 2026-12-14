"""Day-ahead allowance for the largest daily net-load under-forecast, conditioned on the wind forecast."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

import run_rts_deliverability as rd

WINDOW = 60
QUANTILE = .9
LAG = 2


def daily_underforecast(actual, forecast):
    error = actual.sum(axis=1) - forecast.sum(axis=1)
    return np.maximum(0, error.reshape(-1, 24).max(axis=1))


def daily_wind_forecast(error_scale=1.):
    forecast = rd.series("WIND", "wind", False).to_numpy().sum(axis=1)
    if error_scale != 1:
        realized = rd.series("WIND", "wind", True).to_numpy().sum(axis=1)
        forecast = realized + error_scale * (forecast - realized)
    return forecast.reshape(-1, 24).mean(axis=1)


def quantile_line(feature, response, quantile):
    count = len(response)
    design = np.column_stack((np.ones(count), feature))
    cost = np.concatenate((np.zeros(2), np.full(count, quantile), np.full(count, 1 - quantile)))
    equality = np.hstack((design, np.eye(count), -np.eye(count)))
    bounds = [(None, None)] * 2 + [(0, None)] * (2 * count)
    solution = linprog(cost, A_eq=equality, b_eq=response, bounds=bounds, method="highs")
    assert solution.status == 0
    return solution.x[:2]


def wind_conditioned_allowance(underforecast, wind, days, window=WINDOW, quantile=QUANTILE, lag=LAG):
    allowance = np.empty(len(days))
    for position, day in enumerate(days):
        history = slice(day - lag - window + 1, day - lag + 1)
        assert history.start >= 0
        scale = wind[history].std()
        intercept, slope = quantile_line(wind[history] / scale, underforecast[history], quantile)
        allowance[position] = max(0., intercept + slope * wind[day] / scale)
    return allowance
