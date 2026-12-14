import argparse

import numpy as np
import pandas as pd

from rts_highs import RESULTS

TOLERANCE = .01


def summarize(frame, preparation, rng, draws):
    wide = frame.pivot(index=["day", "hour"], columns="policy", values="shed_mwh")
    assert wide.notna().all().all()
    differences = wide["online"] - wide["rolling"]
    days = differences.groupby("day").mean().to_numpy()
    metrics = []
    for policy, subset in frame.groupby("policy"):
        daily = subset.groupby("day").first()
        metrics.append(dict(preparation=preparation, policy=policy, hours=len(subset),
            allowance_mw=subset.allowance_mw.mean(), coverage_pct=100 * (daily.allowance_mw >= daily.daily_ramp_mw).mean(),
            shed_mwh=subset.shed_mwh.mean(), unlimited_mwh=subset.unlimited_shed_mwh.mean(),
            relaxed_line_mwh=subset.pooled_shed_mwh.mean(), curtailment_hours=(subset.shed_mwh > TOLERANCE).sum(),
            shed_despite_covered_daily_ramp=((subset.allowance_mw >= subset.daily_ramp_mw) & (subset.shed_mwh > TOLERANCE)).sum(),
            line_limit_hours=(subset.shed_mwh - subset.pooled_shed_mwh > TOLERANCE).sum(),
            cap_limit_hours=(subset.shed_mwh - subset.unlimited_shed_mwh > TOLERANCE).sum()))
    intervals = []
    for block in (7, 30):
        starts = rng.integers(len(days), size=(draws, int(np.ceil(len(days) / block)), 1))
        indices = (starts + np.arange(block)).reshape(draws, -1)[:, :len(days)] % len(days)
        lower, upper = np.quantile(days[indices].mean(axis=1), [.025, .975])
        intervals.append(dict(preparation=preparation, block_days=block, online_minus_rolling_mwh=days.mean(),
            lower_95=lower, upper_95=upper, differing_hours=(differences.abs() > TOLERANCE).sum()))
    return metrics, intervals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(241206)
    metrics, intervals = [], []
    for preparation, suffix in (("energy only", ""), ("10% headroom target", "_prepared")):
        frame = pd.read_csv(RESULTS / f"rts_deliverability{suffix}_hourly.csv.gz")
        assert frame.hour.nunique() == 6624 and frame.base_shed_mw.max() < TOLERANCE
        if args.smoke:
            frame = frame[frame.day.between(90, 119)].copy()
            identical = frame.assign(shed_mwh=frame.unlimited_shed_mwh)
            _, check = summarize(identical, preparation, rng, 50)
            assert all(item["lower_95"] == item["upper_95"] == 0 for item in check)
        current_metrics, current_intervals = summarize(frame, preparation, rng, 50 if args.smoke else 1000)
        metrics.extend(current_metrics)
        intervals.extend(current_intervals)
    for records, name in ((metrics, "metrics"), (intervals, "intervals")):
        output = pd.DataFrame(records)
        print(output.to_string(index=False))
        if not args.smoke:
            output.to_csv(RESULTS / f"rts_deliverability_{name}.csv", index=False)


if __name__ == "__main__":
    main()
