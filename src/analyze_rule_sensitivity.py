"""Offline coverage of the wind-based under-forecast target for several windows and quantile levels.

No unit commitment is solved. Each setting is scaled to the mean of the rolling allowance at
scales 1.0, 1.4 and 1.7, and compared with the scaled rolling allowance on the same days.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from run_rts_reserve_level import OUTPUT, RULE_LEVELS, policy_targets, system
from underforecast_rule import daily_underforecast, daily_wind_forecast, wind_conditioned_allowance

WINDOWS = (30, 45, 60, 75, 87)
QUANTILES = (.8, .9, .95)


def evaluate(name, window, quantile, allowance, underforecast, mean_level):
    rows = []
    for level in RULE_LEVELS:
        target = allowance * level * mean_level / allowance.mean()
        rows.append(dict(rule=name, window_days=window, quantile=quantile, scale=level,
                         coverage_pct=100 * np.mean(underforecast <= target),
                         mean_uncovered_mw=float(np.mean(np.maximum(0, underforecast - target)))))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    net = system()
    load, clean = net["load"], net["clean"]
    targets = policy_targets(load, clean)
    days = targets.index.to_numpy()
    underforecast = daily_underforecast(load[0] - clean[0], load[1] - clean[1])
    wind = daily_wind_forecast()
    mean_level = targets.rolling_x100.mean()
    rows = evaluate("rolling allowance", 30, .95, targets.rolling_x100.to_numpy(), underforecast[days], mean_level)
    settings = [(WINDOWS[2], QUANTILES[1])] if args.smoke else [(w, q) for w in WINDOWS for q in QUANTILES]
    for window, quantile in settings:
        allowance = wind_conditioned_allowance(underforecast, wind, days, window=window, quantile=quantile)
        rows += evaluate("wind-based", window, quantile, allowance, underforecast[days], mean_level)
    table = pd.DataFrame(rows)
    name = "rule_sensitivity_smoke.csv" if args.smoke else "rule_sensitivity.csv"
    table.to_csv(OUTPUT / name, index=False)
    print(table.pivot_table(index=["rule", "window_days", "quantile"], columns="scale",
                            values="mean_uncovered_mw").round(1).to_string())


if __name__ == "__main__":
    main()
