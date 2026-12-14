import argparse

import numpy as np
import pandas as pd

from rts_highs import RESULTS

METRICS = ["initial_operating_cost_dollars_h", "response_unserved_mwh"]


def paired(frame, draws, metrics=METRICS):
    wide = frame.pivot(index="day", columns="policy", values=list(metrics))
    assert wide.notna().all().all() and np.all(np.diff(wide.index) == 1)
    delta = wide.xs("online", axis=1, level="policy") - wide.xs("rolling", axis=1, level="policy")
    rng = np.random.default_rng(20261125)
    records = []
    for block in (7, 30):
        starts = rng.integers(len(delta), size=(draws, int(np.ceil(len(delta) / block)), 1))
        indices = (starts + np.arange(block)).reshape(draws, -1)[:, :len(delta)] % len(delta)
        lower, upper = np.quantile(delta.to_numpy()[indices].mean(axis=1), [.025, .975], axis=0)
        records.extend(dict(metric=metric, block_days=block, online_minus_rolling=delta[metric].mean(),
                            lower_95=low, upper_95=high)
                       for metric, low, high in zip(delta.columns, lower, upper))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args().smoke
    suffix = "_smoke" if smoke else ""
    frame = pd.read_csv(RESULTS / f"rts_headroom_frontier{suffix}.csv")
    assert frame.groupby(["day", "headroom_target_pct"]).policy.nunique().eq(2).all()
    assert frame.initial_shed_mw.max() < .01
    forecasts = frame[frame.headroom_target_pct.eq(-1.)]
    summary = frame.groupby(["headroom_target_pct", "policy"], as_index=False)[
        [*METRICS, "allowance_mw", "available_headroom_mw", "unmet_headroom_target_mw"]].mean()
    intervals = paired(forecasts, 50 if smoke else 2000)
    if smoke:
        identical = paired(forecasts.assign(**{metric: 1. for metric in METRICS}), 50)
        assert identical[["online_minus_rolling", "lower_95", "upper_95"]].eq(0).all().all()
    else:
        summary.to_csv(RESULTS / "rts_headroom_frontier_summary.csv", index=False)
        intervals.to_csv(RESULTS / "rts_headroom_frontier_intervals.csv", index=False)
    print(summary.to_string(index=False))
    print(intervals.to_string(index=False))


if __name__ == "__main__":
    main()
