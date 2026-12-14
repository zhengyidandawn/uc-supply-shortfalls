import argparse
import json

import pandas as pd

from analyze_rts_headroom_frontier import RESULTS, paired
from analyze_rts_sequential import sequential_stem, trajectory_options, validate_scored_hours


METRICS = ("cost_dollars", "unserved_mwh")
WEIGHTS = (0, 1000, 2000, 10000, 100000)


def paired_days(frame, expected_days):
    assert frame.day.nunique() == expected_days
    assert set(frame.policy) == {"online", "rolling"}
    keys = ["day", "hour", "policy"]
    assert not frame.duplicated(keys).any()
    assert frame.groupby(["day", "policy"]).size().eq(24).all()
    assert frame.groupby(["day", "hour"]).size().eq(2).all()
    assert frame[list(METRICS)].notna().all().all()
    assert frame[list(METRICS)].ge(0).all().all()
    return frame.groupby(["day", "policy"], as_index=False)[list(METRICS)].sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--window-only", action="store_true")
    trajectory_options(parser)
    args = parser.parse_args()
    if args.window_only and (args.extended or args.alternate):
        parser.error("--extended and --alternate require the full-period weight analysis")
    smoke = args.smoke
    records = []
    realized_gaps = {}
    sample_keys = None
    for gap, tag in ((.01, "10"), (.005, "05")):
        path = RESULTS / ("rts_sequential.csv.gz" if gap == .01 else
                          f"rts_sequential_sensitivity_30d_gap{tag}.csv.gz")
        if gap == .01 and not path.is_file():
            chunks = RESULTS / "rts_sequential_chunks"
            checkpoint = json.loads((chunks / "checkpoint.json").read_text(encoding="utf-8"))
            if checkpoint["next_day"] < 120:
                raise SystemExit("The first 30 scored days of the 1% run are still incomplete.")
            frame = pd.concat([pd.read_csv(chunks / f"day_{day:03d}.csv")
                               for day in range(90, 120)], ignore_index=True)
        else:
            frame = pd.read_csv(path).query("90 <= day < 120").copy()
        validate_scored_hours(frame, range(90, 120), gap)
        keys = pd.MultiIndex.from_frame(frame[["day", "hour", "policy"]]).sort_values()
        assert sample_keys is None or sample_keys.equals(keys)
        sample_keys = keys
        daily = paired_days(frame, 30)
        means = daily.groupby("policy")[list(METRICS)].mean()
        realized_gaps[str(gap)] = float(frame.schedule_relative_gap.max())
        for metric in METRICS:
            records.append({"relative_gap_target": gap, "metric": metric,
                "online_mean_per_day": means.loc["online", metric],
                "rolling_mean_per_day": means.loc["rolling", metric],
                "online_minus_rolling_per_day": means.loc["online", metric] - means.loc["rolling", metric],
                "maximum_realized_relative_gap": realized_gaps[str(gap)]})
    result = pd.DataFrame(records)
    if args.window_only:
        if not smoke:
            result.to_csv(RESULTS / "rts_sequential_solver_sensitivity.csv", index=False)
        print(result.to_string(index=False))
        return

    weighting_stem = sequential_stem("highs", args.extended, args.alternate)
    weighting_gap = .005 if args.extended else .01
    frame = pd.read_csv(RESULTS / f"{weighting_stem}.csv.gz")
    validate_scored_hours(frame, range(90, 366), weighting_gap)
    if smoke:
        frame = frame.loc[frame.day.lt(135)]
    daily = paired_days(frame, 45 if smoke else 276)
    means = daily.groupby("policy")[list(METRICS)].mean()
    difference = means.loc["online"] - means.loc["rolling"]
    break_even = -difference.cost_dollars / difference.unserved_mwh if difference.unserved_mwh else None
    weighted_columns = []
    for weight in WEIGHTS:
        column = f"weighted_cost_{weight}"
        daily[column] = daily.cost_dollars + weight * daily.unserved_mwh
        weighted_columns.append(column)
    weighted = paired(daily, 2000, tuple(weighted_columns))
    weighted.insert(0, "unserved_energy_weight_dollars_per_mwh",
                    weighted.pop("metric").map(dict(zip(weighted_columns, WEIGHTS))))
    assert weighted.groupby("block_days").size().eq(len(WEIGHTS)).all()
    assert weighted.loc[weighted.unserved_energy_weight_dollars_per_mwh.eq(0),
                        "online_minus_rolling"].sub(difference.cost_dollars).abs().lt(1e-7).all()
    protocol = {"status": "passed", "sample": "first 30 scored days, day indices 90-119",
        "paired_policy_hours": 720, "shared_initialization_days": 7,
        "solver_gap_targets": [0.01, 0.005], "maximum_realized_gap_by_target": realized_gaps,
        "weighting_relative_gap_target": weighting_gap,
        "weighting_days": int(daily.day.nunique()), "point_estimate_break_even_dollars_per_mwh": break_even,
        "bootstrap": {"method": "paired circular day blocks", "replicates": 2000,
            "block_days": [7, 30], "seed": 20261125},
        "scope": "Descriptive solver sensitivity over 30 days; joint paired resampling for post-dispatch weighting at fixed schedules."}
    if not smoke:
        result.to_csv(RESULTS / "rts_sequential_solver_sensitivity.csv", index=False)
        weighted.to_csv(RESULTS / f"{weighting_stem}_service_weights.csv", index=False)
        (RESULTS / f"{weighting_stem}_solver_sensitivity_protocol.json").write_text(
            json.dumps(protocol, indent=2), encoding="utf-8")
    print(result.to_string(index=False))
    print(weighted.to_string(index=False))
    print(f"Point-estimate break-even weight: {break_even}")


if __name__ == "__main__":
    main()
