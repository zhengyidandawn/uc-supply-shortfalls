import argparse
import json

import pandas as pd
import highspy

from analyze_rts_headroom_frontier import RESULTS, paired
from rts_highs import THREADS


def sequential_stem(solver, extended=False, alternate=False):
    if alternate:
        return "rts_sequential_seed71_parallel"
    stem = "rts_sequential" if solver == "highs" else f"rts_sequential_{solver}"
    return f"{stem}_sensitivity_30d_gap05_full" if extended else stem


def validate_scored_hours(frame, scored_days, target_gap):
    assert set(frame.day) == set(scored_days)
    assert set(frame.policy) == {"online", "rolling"}
    assert (frame.hour // 24).eq(frame.day).all()
    assert not frame.duplicated(["hour", "policy"]).any()
    assert frame.groupby(["day", "policy"]).size().eq(24).all()
    assert len(frame) == 48 * len(scored_days)
    assert frame.schedule_relative_gap.between(0, target_gap + 1e-8).all()
    assert frame.groupby(["day", "policy"]).schedule_relative_gap.nunique().eq(1).all()


def trajectory_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--extended", action="store_true")
    group.add_argument("--alternate", action="store_true")


def main(smoke, solver="highs", extended=False, alternate=False):
    stem = sequential_stem(solver, extended, alternate)
    target_gap = .005 if extended else .01
    suffix = "_smoke" if smoke else ""
    frame = pd.read_csv(RESULTS / f"{stem}{suffix}.csv.gz")
    validate_scored_hours(frame, range(90, 92 if smoke else 366), target_gap)
    assert (frame.forecast_upward_headroom_mw + frame.forecast_headroom_gap_mw
            >= frame.target_mw - 1e-3).all()
    frame["curtailment_hour"] = frame.unserved_mwh.gt(.01).astype(int)
    frame["penalty_inclusive_score_dollars"] = frame.cost_dollars + 100_000 * frame.unserved_mwh
    daily = frame.groupby(["day", "policy"], as_index=False).agg(
        cost_dollars=("cost_dollars", "sum"), unserved_mwh=("unserved_mwh", "sum"),
        penalty_inclusive_score_dollars=("penalty_inclusive_score_dollars", "sum"),
        curtailment_hours=("curtailment_hour", "sum"), spill_mwh=("spill_mwh", "sum"),
        starts=("starts", "sum"), realized_headroom_mw=("realized_upward_headroom_mw", "mean"),
        forecast_headroom_gap_mw=("forecast_headroom_gap_mw", "mean"))
    summary = daily.groupby("policy").mean(numeric_only=True).drop(columns="day")
    if not smoke:
        intervals = paired(daily, 2000,
                            ("cost_dollars", "unserved_mwh", "penalty_inclusive_score_dollars",
                             "curtailment_hours", "starts"))
        stress_hours = pd.read_csv(RESULTS / "reserve_level/security/uncapped.csv")["hour"].drop_duplicates().to_list()
        assert sorted(hour // 24 for hour in stress_hours) == list(range(90, 366))
        stress = frame.loc[frame.hour.isin(stress_hours)].groupby(["day", "policy"], as_index=False).agg(
            cost_dollars=("cost_dollars", "sum"), unserved_mwh=("unserved_mwh", "sum"),
            penalty_inclusive_score_dollars=("penalty_inclusive_score_dollars", "sum"),
            curtailment_hours=("unserved_mwh", lambda values: int((values > .01).sum())),
            starts=("starts", "sum"))
        stress_summary = stress.groupby("policy").mean(numeric_only=True).drop(columns="day")
        stress_intervals = paired(stress, 2000,
                                  ("cost_dollars", "unserved_mwh", "penalty_inclusive_score_dollars",
                                   "curtailment_hours", "starts"))
        daily.to_csv(RESULTS / f"{stem}_daily.csv", index=False)
        summary.to_csv(RESULTS / f"{stem}_summary.csv")
        intervals.to_csv(RESULTS / f"{stem}_intervals.csv", index=False)
        stress_summary.to_csv(RESULTS / f"{stem}_stress_summary.csv")
        stress_intervals.to_csv(RESULTS / f"{stem}_stress_intervals.csv", index=False)
        solver_name = "HiGHS"
        solver_version = highspy.Highs().version()
        if solver == "scip":
            from pyscipopt import Model

            version_model = Model()
            solver_version = ".".join(str(part) for part in (
                version_model.getMajorVersion(), version_model.getMinorVersion(), version_model.getTechVersion()))
            solver_name = "SCIP"
        protocol = {"status": "passed", "scored_days": int(daily.day.nunique()),
            "scored_hours": int(frame.hour.nunique()), "daily_ahead_horizon_hours": 24,
            "pretest_history_days": 7, "paired_unit_commitment_schedules": 552,
            "relative_gap_target": target_gap,
            "solver": solver_name, "solver_version": solver_version,
            "solver_threads": THREADS if solver == "highs" else 1, "per_schedule_time_limit_seconds": None,
            "schedules_above_target_gap": int(frame.groupby(["day", "policy"])
                .schedule_relative_gap.first().gt(target_gap + 1e-8).sum()),
            "maximum_final_relative_gap": float(frame.schedule_relative_gap.max()),
            "contingency_model": "intact network; no stochastic outage probability",
            "bootstrap": {"method": "paired circular day blocks", "replicates": 2000,
                          "block_days": [7, 30], "seed": 20261125},
            "scope": "RTS-GMLC synthetic system, 2020 operating year; hourly realized dispatch under day-ahead sequential unit commitment"}
        (RESULTS / f"{stem}_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
        print(intervals.to_string(index=False))
        print("Daily-maximum ramp subset")
        print(stress_summary.to_string())
        print(stress_intervals.to_string(index=False))
    print(summary.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--solver", choices=["highs", "scip"], default="highs")
    trajectory_options(parser)
    args = parser.parse_args()
    if args.smoke and args.extended:
        parser.error("--extended requires the complete scored period")
    if (args.extended or args.alternate) and args.solver != "highs":
        parser.error("--extended and --alternate require HiGHS")
    main(args.smoke, args.solver, args.extended, args.alternate)
