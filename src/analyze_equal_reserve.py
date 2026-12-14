from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from analyze_results import RESULTS, regional_thresholds
from analyze_risk_cost_frontier import ADAPTIVE_PREDICTIONS, SEED


def compare(frame, peaks, days, rng, replicates):
    frame = frame.assign(block=(frame.timestamp_utc - frame.window_start_utc).dt.days // days)
    blocks = pd.MultiIndex.from_frame(frame[["window_start_utc", "block"]].drop_duplicates())
    weights = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=replicates)
    weights = np.vstack([np.ones(len(blocks), dtype=int), weights])
    estimates = []
    for (region, horizon), local in frame.groupby(["region", "horizon_h"]):
        index = blocks.get_indexer(pd.MultiIndex.from_frame(local[["window_start_utc", "block"]]))
        peak = peaks[(region, horizon)]["pretest_peak_demand_mw"]
        adaptive = local.adaptive_reserve_mw.to_numpy()
        baseline = local.global_calibration.to_numpy()
        target = local.target_mw.to_numpy()
        ratio = np.divide(target, baseline, out=np.where(target > 0, np.inf, -np.inf), where=baseline > 0)
        counts = np.bincount(index, minlength=len(blocks))
        sizes = weights @ counts
        assert (sizes > 0).all()
        adaptive_total = weights @ np.bincount(index, weights=adaptive, minlength=len(blocks))
        baseline_total = weights @ np.bincount(index, weights=baseline, minlength=len(blocks))
        scale = adaptive_total / baseline_total
        assert np.isfinite(scale).all() and (scale >= 0).all()
        adaptive_shortage = np.maximum(target - adaptive, 0)
        adaptive_gap = weights @ np.bincount(index, weights=adaptive_shortage, minlength=len(blocks))
        adaptive_misses = weights @ np.bincount(index, weights=adaptive_shortage > 0, minlength=len(blocks))
        uniform_gap = np.zeros(len(weights))
        uniform_misses = np.zeros(len(weights))
        for block_index in np.flatnonzero(counts):
            selected = index == block_index
            order = np.argsort(ratio[selected])
            sorted_ratios = ratio[selected][order]
            cum_target = np.r_[0., np.cumsum(target[selected][order])]
            cum_reserve = np.r_[0., np.cumsum(baseline[selected][order])]
            split = np.searchsorted(sorted_ratios, scale, side="right")
            misses = len(sorted_ratios) - split
            gaps = (cum_target[-1] - cum_target[split]) - scale * (cum_reserve[-1] - cum_reserve[split])
            uniform_gap += weights[:, block_index] * np.maximum(gaps, 0)
            uniform_misses += weights[:, block_index] * misses
        assert np.isclose((scale[0] * baseline).mean(), adaptive.mean())
        assert np.isclose(uniform_gap[0], np.maximum(target - scale[0] * baseline, 0).sum())
        assert uniform_misses[0] == np.count_nonzero(target > scale[0] * baseline)
        estimates.append(np.column_stack([
            (adaptive_total - baseline_total) / sizes / peak, (adaptive_gap - uniform_gap) / sizes / peak,
            (uniform_misses - adaptive_misses) / sizes,
        ]) * 100)
    return np.mean(estimates, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    frame = pd.read_csv(ADAPTIVE_PREDICTIONS, parse_dates=["timestamp_utc", "window_start_utc"])
    peaks = regional_thresholds(frame.window_start_utc.min())
    if args.smoke:
        frame = frame.loc[(frame.region == "ERCO") & (frame.horizon_h == 24)]
    rng = np.random.default_rng(SEED)
    rows = []
    for horizon, group in frame.groupby("horizon_h"):
        for days in (7, 30):
            values = compare(group, peaks, days, rng, 100 if args.smoke else 1000)
            for metric_index, metric in enumerate(("uplift_pct_peak", "shortfall_pct_peak", "coverage_pp")):
                point, *draws = values[:, metric_index]
                lower, upper = np.quantile(draws, [0.025, 0.975])
                rows.append(dict(horizon_h=horizon, block_days=days, metric=metric,
                                 point=point, lower_95=lower, upper_95=upper))
    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    if not args.smoke:
        result.to_csv(RESULTS / "equal_reserve_adaptation.csv", index=False)


if __name__ == "__main__":
    main()
