"""Coverage and shortfall of the rolling residual allowance scaled by a common factor.

The 2024 replay uses the online and rolling residual allowances with a six-hour
additional outcome delay. Scaling every rolling allowance by one factor traces how
coverage and shortfall change with the allowance level. The online allowance is
compared with this curve at its own mean level.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from analyze_release_sensitivity import replay
from analyze_results import PREDICTIONS, RESULTS, regional_thresholds

SCALES = np.round(np.arange(0.70, 1.5001, 0.05), 2)
UNIT_SCALE = int(np.flatnonzero(np.isclose(SCALES, 1.0))[0])
DELAY = 6
SEED = 20261125
BLOCK_DAYS = (7, 30)
OUTPUT = RESULTS / "ba_level_frontier"


def replayed_series(frame):
    parts = []
    for (_, horizon), local in frame.groupby(["region", "horizon_h"]):
        issued = replay(local, horizon, DELAY)
        parts.append(issued.loc[issued.timestamp_utc >= pd.Timestamp("2024-01-01", tz="UTC")])
    return pd.concat(parts, ignore_index=True)


def block_sums(local, index, count):
    target = local.target_mw.to_numpy()
    rolling = local.recent_calibration.to_numpy()
    online = local.adaptive_reserve_mw.to_numpy()
    allowances = np.column_stack([rolling * scale for scale in SCALES] + [online])
    covered = target[:, None] <= allowances + 1e-9
    shortfall = np.maximum(target[:, None] - allowances, 0)
    sums = {}
    for name, values in (("covered", covered), ("allowance", allowances), ("shortfall", shortfall)):
        sums[name] = np.column_stack([np.bincount(index, weights=values[:, column], minlength=count)
                                      for column in range(values.shape[1])])
    sums["origins"] = np.bincount(index, minlength=count)
    return sums


def frontier_draws(frame, peaks, days, rng, replicates):
    frame = frame.assign(block=(frame.timestamp_utc - pd.Timestamp("2024-01-01", tz="UTC")).dt.days // days)
    blocks = np.sort(frame.block.unique())
    weights = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=replicates)
    weights = np.vstack([np.ones(len(blocks), dtype=int), weights])
    results = {name: [] for name in ("coverage", "allowance", "shortfall")}
    for (region, horizon), local in frame.groupby(["region", "horizon_h"]):
        index = np.searchsorted(blocks, local.block.to_numpy())
        sums = block_sums(local, index, len(blocks))
        sizes = weights @ sums["origins"]
        assert (sizes > 0).all()
        peak = peaks[(region, horizon)]["pretest_peak_demand_mw"]
        results["coverage"].append(100 * (weights @ sums["covered"]) / sizes[:, None])
        results["allowance"].append(100 * (weights @ sums["allowance"]) / sizes[:, None] / peak)
        results["shortfall"].append(100 * (weights @ sums["shortfall"]) / sizes[:, None] / peak)
    return {name: np.mean(values, axis=0) for name, values in results.items()}


def at_level(levels, values, level):
    order = np.argsort(levels)
    return np.interp(level, levels[order], values[order], left=np.nan, right=np.nan)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    fields = ["timestamp_utc", "window_start_utc", "region", "horizon_h", "target_mw", "global_calibration"]
    frame = pd.read_csv(PREDICTIONS, usecols=fields, parse_dates=fields[:2])
    peaks = regional_thresholds(frame.window_start_utc.min())
    if args.smoke:
        frame = frame.loc[frame.region.isin(["ERCO", "CISO"]) & frame.horizon_h.eq(24)]
    series = replayed_series(frame)
    assert series.notna().all().all()
    rng = np.random.default_rng(SEED)
    replicates = 100 if args.smoke else 1000
    curve_rows, contrast_rows = [], []
    for horizon, local in series.groupby("horizon_h"):
        for days in BLOCK_DAYS:
            draws = frontier_draws(local, peaks, days, rng, replicates)
            rolling = {name: values[:, :-1] for name, values in draws.items()}
            online = {name: values[:, -1] for name, values in draws.items()}
            if days == BLOCK_DAYS[0]:
                for position, scale in enumerate(SCALES):
                    curve_rows.append(dict(horizon_h=horizon, scale=scale, policy="rolling",
                                           **{f"{name}_point": rolling[name][0, position] for name in rolling}))
                curve_rows.append(dict(horizon_h=horizon, scale=np.nan, policy="online",
                                       **{f"{name}_point": online[name][0] for name in online}))
            for metric in ("coverage", "allowance", "shortfall"):
                difference = online[metric] - rolling[metric][:, UNIT_SCALE]
                lower, upper = np.quantile(difference[1:], [.025, .975])
                contrast_rows.append(dict(horizon_h=horizon, block_days=days, metric=metric, comparison="unscaled",
                                          online=online[metric][0], rolling=rolling[metric][0, UNIT_SCALE],
                                          difference=difference[0], lower_95=lower, upper_95=upper,
                                          finite_draws=len(difference) - 1,
                                          online_allowance_pct_peak=online["allowance"][0]))
            for metric in ("coverage", "shortfall"):
                matched = np.array([at_level(rolling["allowance"][draw], rolling[metric][draw],
                                             online["allowance"][draw]) for draw in range(len(online[metric]))])
                difference = online[metric] - matched
                finite = difference[1:][np.isfinite(difference[1:])]
                lower, upper = np.quantile(finite, [.025, .975])
                contrast_rows.append(dict(horizon_h=horizon, block_days=days, metric=metric, comparison="same_level",
                                          online=online[metric][0], rolling=matched[0],
                                          difference=difference[0], lower_95=lower, upper_95=upper,
                                          finite_draws=len(finite), online_allowance_pct_peak=online["allowance"][0]))
    curve = pd.DataFrame(curve_rows)
    contrasts = pd.DataFrame(contrast_rows)
    pd.set_option("display.width", 200)
    print(curve.loc[curve.horizon_h.eq(curve.horizon_h.max())].round(4).to_string(index=False))
    print(contrasts.round(5).to_string(index=False))
    folder = OUTPUT / ("smoke" if args.smoke else "full")
    folder.mkdir(parents=True, exist_ok=True)
    curve.to_csv(folder / "ba_level_curve.csv", index=False)
    contrasts.to_csv(folder / "ba_level_contrasts.csv", index=False)
    (folder / "ba_level_protocol.json").write_text(json.dumps(dict(
        period="2024-01-01 through 2024-12-20 UTC", additional_delay_h=DELAY, scales=SCALES.tolist(),
        bootstrap=dict(replicates=replicates, block_days=list(BLOCK_DAYS), seed=SEED,
                       blocks="calendar blocks from 1 January 2024 shared across areas and allowances"),
        aggregation="equal weight across areas; allowance and shortfall in percent of pretest peak demand",
        regions=sorted(series.region.unique().tolist()), horizons_h=sorted(series.horizon_h.unique().tolist())),
        indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
