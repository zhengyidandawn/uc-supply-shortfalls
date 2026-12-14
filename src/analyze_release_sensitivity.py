from __future__ import annotations

import argparse
import json
from collections import deque

import numpy as np
import pandas as pd

from analyze_equal_reserve import compare
from analyze_results import PREDICTIONS, PRIMARY_LEVEL, RESULTS, regional_thresholds
from run_adaptive_conformal import adaptive_reserves


def recent_reserves(times, targets, global_reserves, release_hours, first_scored):
    scores = targets - global_reserves
    release = np.timedelta64(release_hours, "h")
    lookback = np.timedelta64(30, "D")
    past = deque()
    next_release = 0
    output = global_reserves.copy()
    for index in range(first_scored, len(times)):
        cutoff = times[index] - release
        while next_release < index and times[next_release] <= cutoff:
            past.append(next_release)
            next_release += 1
        while past and times[past[0]] <= cutoff - lookback:
            past.popleft()
        if past:
            values = scores[list(past)]
            rank = min(len(values), int(np.ceil((len(values) + 1) * PRIMARY_LEVEL)))
            output[index] = max(0.0, global_reserves[index] + np.partition(values, rank - 1)[rank - 1])
    return output


def replay(local, horizon, extra_delay):
    local = local.sort_values("timestamp_utc").reset_index(drop=True)
    times = local.timestamp_utc.to_numpy(dtype="datetime64[ns]")
    target = local.target_mw.to_numpy()
    global_reserves = local.global_calibration.to_numpy()
    first_window = local.window_start_utc.eq(local.window_start_utc.iloc[0]).sum()
    release_hours = horizon + extra_delay
    first_scored = int(np.searchsorted(times, times[first_window - 1] + np.timedelta64(release_hours, "h")))
    adaptive, _ = adaptive_reserves(
        target[:first_window], global_reserves[:first_window], target[first_scored:],
        global_reserves[first_scored:], times[first_scored:], gamma=0.005, horizon=release_hours,
        initial_reserve=global_reserves[:first_window], initial_times=times[:first_window],
    )
    recent = recent_reserves(times, target, global_reserves, release_hours, first_scored)
    return local.iloc[first_scored:].assign(adaptive_reserve_mw=adaptive, recent_calibration=recent[first_scored:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    fields = ["timestamp_utc", "window_start_utc", "region", "horizon_h", "target_mw", "global_calibration"]
    frame = pd.read_csv(PREDICTIONS, usecols=fields, parse_dates=fields[:2])
    assert not frame.duplicated(["region", "horizon_h", "timestamp_utc"]).any()
    peaks = regional_thresholds(frame.window_start_utc.min())
    if args.smoke:
        frame = frame.loc[frame.region.eq("ERCO") & frame.horizon_h.eq(24)]
    rng = np.random.default_rng(241206)
    rows = []
    for delay in (0, 6):
        replayed = []
        for (_, horizon), local in frame.groupby(["region", "horizon_h"]):
            issued = replay(local, horizon, delay)
            if args.smoke:
                changed = local.sort_values("timestamp_utc").copy()
                origin = changed.timestamp_utc.iloc[800]
                changed.loc[changed.timestamp_utc.eq(origin), "target_mw"] += 100_000
                altered = replay(changed, horizon, delay)
                unreleased = issued.timestamp_utc < origin + pd.Timedelta(hours=horizon + delay)
                columns = ["adaptive_reserve_mw", "recent_calibration"]
                np.testing.assert_allclose(issued.loc[unreleased, columns], altered.loc[unreleased, columns])
                if delay == 0:
                    saved = pd.read_csv(RESULTS / "adaptive_conformal_predictions.csv.gz", parse_dates=["timestamp_utc"])
                    matched = saved.loc[saved.region.eq("ERCO") & saved.horizon_h.eq(24)].sort_values("timestamp_utc")
                    assert np.array_equal(matched.timestamp_utc, issued.timestamp_utc)
                    np.testing.assert_allclose(matched.adaptive_reserve_mw, issued.adaptive_reserve_mw)
            replayed.append(issued.loc[issued.timestamp_utc >= pd.Timestamp("2024-01-01", tz="UTC")])
        eligible = pd.concat(replayed, ignore_index=True)
        for horizon, local in eligible.groupby("horizon_h"):
            for comparator in ("global_calibration", "recent_calibration"):
                comparison = local.assign(global_calibration=local[comparator])
                for days in (7, 30):
                    count = 100 if args.smoke else 1000
                    draws = compare(comparison, peaks, days, rng, count)
                    for index, metric in ((0, "reserve_pct_peak"), (1, "shortfall_pct_peak"), (2, "coverage_pp")):
                        lower, upper = np.quantile(draws[1:, index], (0.025, 0.975))
                        rows.append(dict(horizon_h=horizon, additional_delay_h=delay, comparator=comparator,
                                         origins=len(local), block_days=days, metric=metric, point=draws[0, index],
                                         lower_95=lower, upper_95=upper))
    output = pd.DataFrame(rows)
    assert np.isfinite(output[["point", "lower_95", "upper_95"]]).all().all()
    print(output.loc[output.metric.eq("shortfall_pct_peak")].to_string(index=False))
    if not args.smoke:
        output.to_csv(RESULTS / "release_sensitivity.csv", index=False)
        (RESULTS / "release_sensitivity_protocol.json").write_text(json.dumps({
            "status": "completed", "assessment_period": "2024-01-01 through 2024-12-20 UTC",
            "regions": sorted(frame.region.unique().tolist()), "horizons_h": [1, 4, 12, 24],
            "methods": ["adaptive residual feedback", "global residual calibration",
                        "30-day trailing residual quantile"],
            "label_release_delay_h": [1, 4, 12, 24],
            "additional_delay_sensitivity_h": [0, 6], "bootstrap_replicates": 1000,
            "bootstrap_blocks_days": [7, 30], "intervals": "Pointwise paired percentile intervals.",
            "trailing_quantile": "0.95 quantile of mature global forecast residuals in the preceding 30 days.",
            "online_update": "Fixed gamma=0.005; only outcomes released by origin time are used.",
            "denominator": "Area-specific 2021-2022 pretest peak demand; equal-area aggregation.",
        }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
