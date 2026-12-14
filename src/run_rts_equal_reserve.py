from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from rts_highs import RESULTS, THREADS, run_context
from run_rts_deliverability import Dispatch, allowances, inputs, smoke_network
from run_rts_sequential import DayAhead, duration_after, replay_hour


CALIBRATION_DAYS = (60, 89)
TEST_START = 90
RELATIVE_GAP = .01
SOLVER_SEED = 28
RESERVE_REPAIR_DAY = 94
RESERVE_REPAIR_UNIT = 56


def prepare_targets(actual, forecast, trailing_match=False):
    preperiod = allowances(actual, forecast, scored_start=CALIBRATION_DAYS[0])
    calibration = preperiod.loc[CALIBRATION_DAYS[0]:CALIBRATION_DAYS[1]]
    assert len(calibration) == CALIBRATION_DAYS[1] - CALIBRATION_DAYS[0] + 1
    rolling_mean = float(calibration.rolling_mw.mean())
    online_mean = float(calibration.online_mw.mean())
    assert rolling_mean > 0 and online_mean > 0
    scale = online_mean / rolling_mean
    test_allowances = allowances(actual, forecast, scored_start=TEST_START)
    if trailing_match:
        history = pd.concat([calibration, test_allowances])
        scales = []
        for day in test_allowances.index:
            previous = history.loc[day - 30:day - 1]
            assert len(previous) == 30
            trailing_rolling_mean = float(previous.rolling_mw.mean())
            trailing_online_mean = float(previous.online_mw.mean())
            assert trailing_rolling_mean > 0 and trailing_online_mean > 0
            scales.append(trailing_online_mean / trailing_rolling_mean)
        test_allowances["scale_factor"] = scales
    else:
        test_allowances["scale_factor"] = scale
    test_allowances["matched_rolling_mw"] = test_allowances.rolling_mw * test_allowances.scale_factor
    assert test_allowances.matched_rolling_mw.notna().all()
    assert test_allowances.matched_rolling_mw.ge(0).all()
    return calibration, test_allowances, scale


def main(smoke=False, resume=False, trailing_match=False, repair_day94=False):
    thermal, mapping, incidence, susceptance, limits, load, clean = inputs()
    actual = load[0] - clean[0]
    forecast = load[1] - clean[1]
    calibration, targets, scale = prepare_targets(actual, forecast, trailing_match)
    fixed_targets = None
    if repair_day94:
        _, fixed_targets, _ = prepare_targets(actual, forecast, False)
    minimum = thermal["PMin MW"].to_numpy()
    maximum = thermal["PMax MW"].to_numpy()
    ramp = thermal["Ramp Rate MW/Min"].to_numpy() * 60
    fuel = thermal["Fuel Price $/MMBTU"].to_numpy()
    energy = fuel * thermal["HR_avg_0"].to_numpy() / 1000 + thermal["VOM"].to_numpy()
    start_cost = fuel * thermal["Start Heat Hot MBTU"].to_numpy() + thermal["Non Fuel Start Cost $"].to_numpy()
    stop_cost = thermal["Non Fuel Shutdown Cost $"].to_numpy()
    min_up = np.ceil(thermal["Min Up Time Hr"]).astype(int).clip(lower=1).to_numpy()
    min_down = np.ceil(thermal["Min Down Time Hr"]).astype(int).clip(lower=1).to_numpy()
    params = (mapping, incidence, susceptance, limits, minimum, maximum, ramp, energy)
    run_name = "rts_trailing_match" if trailing_match else "rts_equal_reserve"
    output_policy = "trailing_scaled_rolling" if trailing_match else "matched_rolling"
    checkpoint_dir = RESULTS / f"{run_name}_1pct_chunks"
    checkpoint_file = checkpoint_dir / "checkpoint.json"
    result_path = RESULTS / (f"{run_name}_smoke.csv.gz" if smoke else f"{run_name}.csv.gz")
    protocol_path = RESULTS / (f"{run_name}_smoke_protocol.json" if smoke
                               else f"{run_name}_protocol.json")
    first = TEST_START
    start_day = first - 7
    end_day = first + (2 if smoke else 276)
    state = (np.zeros(len(energy)), np.zeros(len(energy)), min_down.copy())
    if resume:
        if smoke or not checkpoint_file.exists():
            raise ValueError("A full-run checkpoint is required for resumption.")
        saved = json.loads(checkpoint_file.read_text(encoding="utf-8"))
        start_day = int(saved["next_day"])
        state = (np.asarray(saved["state"]["on"]), np.asarray(saved["state"]["power"]),
                 np.asarray(saved["state"]["duration"]))
        if start_day > end_day:
            raise ValueError("The saved trajectory extends beyond its final day.")
    elif not smoke and checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise FileExistsError("An earlier equal-reserve trajectory exists; use --resume to continue it.")
    schedule = DayAhead(*params, start_cost, stop_cost, min_up, min_down, "highs")
    schedule.model.option("random_seed", SOLVER_SEED)
    schedule.model.option("threads", int(os.environ.get("HIGHS_THREADS", THREADS)))
    schedule.model.option("mip_rel_gap", RELATIVE_GAP)
    records = []
    protocol = {
        "status": "running",
        "calibration_days": list(CALIBRATION_DAYS),
        "calibration_method": ("rolling ratio of online and rolling mean allowances over the preceding 30 days"
                               if trailing_match else
                               "fixed ratio of online and rolling mean allowances over the preceding 30 days"),
        "calibration_rolling_mean_mw": float(calibration.rolling_mw.mean()),
        "calibration_online_mean_mw": float(calibration.online_mw.mean()),
        "rolling_allowance_scale": None if trailing_match else float(scale),
        "scale_factor_mean": float(targets.scale_factor.mean()),
        "scale_factor_min": float(targets.scale_factor.min()),
        "scale_factor_max": float(targets.scale_factor.max()),
        "test_start_day": TEST_START,
        "scored_days_requested": 2 if smoke else 276,
        "relative_gap_target": RELATIVE_GAP,
        "solver": "HiGHS",
        "solver_seed": SOLVER_SEED,
        "bootstrap": {"method": "paired circular day blocks", "replicates": 2000,
                      "block_days": [7, 30], "seed": 20261125},
        "comparison": ("Online feedback and rolling allowances scaled using only prior issued forecasts."
                       if trailing_match else
                       "Online feedback and a rolling allowance scaled using pretest observations."),
        "reserve_repair": ({"day": RESERVE_REPAIR_DAY, "unit_index": RESERVE_REPAIR_UNIT,
                             "method": "feasibility-first commitment repair"}
                            if repair_day94 else None),
    }
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    with run_context() as env:
        smoke_network(env)
        replay = Dispatch(env, *params, np.zeros(len(energy)), recourse=True)
        replay.origin.bounds(-np.inf, maximum)
        replay.model.costs(replay.shed, 100_000)
        replay.model.costs(replay.spill, 100_000)
        replay.model.costs(replay.power, energy)
        replay.model.costs(replay.up, 0)
        for day in range(start_day, end_day):
            window = slice(day * 24, (day + 1) * 24)
            previous_on, previous_power, duration = state
            target = float(targets.at[day, "matched_rolling_mw"]) if day >= first else 0.0
            print(f"Solving scaled-allowance schedule: day {day}", flush=True)
            if repair_day94 and trailing_match and day == RESERVE_REPAIR_DAY:
                repair_target = float(fixed_targets.at[day, "matched_rolling_mw"])
                print(f"Building reserve-feasible commitment from target {repair_target:.6f}", flush=True)
                baseline_status, _, _, _ = schedule.solve(
                    load[1][window], clean[1][window], repair_target,
                    previous_on, previous_power, duration)
                repaired_status = baseline_status.copy()
                repaired_status[:, RESERVE_REPAIR_UNIT] = 1.0
                status, plan, gap, mip_gap = schedule.solve(
                    load[1][window], clean[1][window], target,
                    previous_on, previous_power, duration,
                    fixed_on=repaired_status, hard_gap=True, time_limit=120)
            else:
                status, plan, gap, mip_gap = schedule.solve(
                    load[1][window], clean[1][window], target, previous_on, previous_power, duration)
            assert 0 <= mip_gap <= RELATIVE_GAP + 1e-8
            ceilings = np.tile(maximum, (24, 1))
            for hour in range(22, -1, -1):
                ceilings[hour] = np.where(status[hour + 1] == 0, schedule.transition,
                                          ceilings[hour + 1] + ramp).clip(max=maximum)
            day_records = []
            for hour, current in enumerate(status):
                position = day * 24 + hour
                starts = np.maximum(0, current - previous_on)
                stops = np.maximum(0, previous_on - current)
                assert ((previous_on == 0) | (duration >= min_up) | (stops == 0)).all()
                assert ((previous_on == 1) | (duration >= min_down) | (starts == 0)).all()
                power, shed, spill = replay_hour(
                    replay, load[0][position], clean[0][position], previous_on, previous_power,
                    current, ceilings[hour], schedule.transition)
                if day >= first:
                    day_records.append({
                        "day": day,
                        "hour": position,
                        "policy": output_policy,
                        "target_mw": target,
                        "scale_factor": float(targets.at[day, "scale_factor"]),
                        "forecast_upward_headroom_mw": np.minimum(maximum * current - plan[hour], ramp).sum(),
                        "realized_upward_headroom_mw": np.minimum(maximum * current - power, ramp).sum(),
                        "forecast_headroom_gap_mw": gap[hour],
                        "starts": starts.sum(),
                        "cost_dollars": energy @ power + start_cost @ starts + stop_cost @ stops,
                        "unserved_mwh": shed,
                        "spill_mwh": spill,
                        "schedule_relative_gap": mip_gap,
                    })
                duration = duration_after(current, previous_on, duration)
                previous_on, previous_power = current, power
            state = (previous_on, previous_power, duration)
            if day >= first:
                records.extend(day_records)
            if not smoke:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                if day >= first:
                    pd.DataFrame(day_records).to_csv(checkpoint_dir / f"day_{day:03d}.csv", index=False)
                temporary = checkpoint_file.with_suffix(".tmp")
                temporary.write_text(json.dumps({"next_day": day + 1, "state": {
                    "on": state[0].tolist(), "power": state[1].tolist(),
                    "duration": state[2].tolist()}}, separators=(",", ":")), encoding="utf-8")
                temporary.replace(checkpoint_file)
            print(f"Completed scaled-allowance day {day}", flush=True)
    scored_paths = [path for path in sorted(checkpoint_dir.glob("day_*.csv"))
                    if int(path.stem[-3:]) >= first]
    frame = (pd.DataFrame(records) if smoke else pd.concat(
        [pd.read_csv(path) for path in scored_paths], ignore_index=True))
    expected_days = range(first, first + (2 if smoke else 276))
    assert set(frame.day) == set(expected_days)
    assert frame.groupby("day").size().eq(24).all()
    assert frame.groupby("day").schedule_relative_gap.nunique().eq(1).all()
    assert frame.schedule_relative_gap.between(0, RELATIVE_GAP + 1e-8).all()
    assert np.isfinite(frame.select_dtypes(include="number")).all().all()
    assert (frame.forecast_upward_headroom_mw + frame.forecast_headroom_gap_mw
            >= frame.target_mw - 1e-3).all()
    frame.to_csv(result_path, index=False, compression="gzip")
    protocol.update({"status": "passed", "scored_days": int(frame.day.nunique()),
                     "scored_hours": int(frame.hour.nunique()),
                     "maximum_final_relative_gap": float(frame.schedule_relative_gap.max()),
                     "schedules_above_target_gap": 0,
                     "mean_test_rolling_allowance_mw": float(targets.rolling_mw.mean()),
                     "mean_test_online_allowance_mw": float(targets.online_mw.mean()),
                     "mean_test_scaled_rolling_allowance_mw": float(targets.matched_rolling_mw.mean()),
                     "observed_test_target_ratio": float(targets.matched_rolling_mw.mean() /
                                                          targets.online_mw.mean()),
                     "result_file": result_path.name})
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(frame.groupby("policy")[["target_mw", "cost_dollars", "unserved_mwh",
                                   "realized_upward_headroom_mw"]].mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trailing-match", action="store_true")
    parser.add_argument("--repair-day94", action="store_true")
    arguments = parser.parse_args()
    if arguments.smoke and arguments.resume:
        parser.error("--smoke and --resume cannot be used together")
    main(arguments.smoke, arguments.resume, arguments.trailing_match, arguments.repair_day94)
