"""One-day interventions from the rolling schedule's realized state, without full-sample matching."""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from run_rts_reserve_level import (OUTPUT, TEST_START, LAST_DAY, build_models, daily_underforecast,
                                   daily_wind_forecast, load_state, run_day, system, wind_conditioned_allowance)
from run_rts_deliverability import allowances
from run_rts_sequential import duration_after


SOURCE = OUTPUT / "full"
DEST = OUTPUT / "common_state"
POLICIES = ("history90", "wind90", "ramp95")
TIME_LIMIT = 60.


def design(net):
    actual = net["load"][0] - net["clean"][0]
    forecast = net["load"][1] - net["clean"][1]
    days = np.arange(TEST_START, LAST_DAY + 1)
    error = daily_underforecast(actual, forecast)
    wind = daily_wind_forecast()
    rolling = allowances(actual, forecast)
    history = np.array([np.sort(error[day - 61:day - 1])[53] for day in days])
    conditioned = wind_conditioned_allowance(error, wind, days)
    targets = pd.DataFrame(dict(day=days, history90=history, wind90=conditioned,
                                ramp95=rolling.rolling_mw.to_numpy(), error=error[days],
                                ramp=rolling.target_mw.to_numpy(), last_label=days - 2)).set_index("day")
    assert (targets["last_label"] < targets.index - 1).all()
    assert targets.notna().all().all()
    for day in [90, 177, 272, 365]:
        check = wind_conditioned_allowance(error[:day - 1], wind[:day + 1], [day])[0]
        np.testing.assert_allclose(check, targets.at[day, "wind90"])
    return targets


def build_states():
    state, start, _ = load_state(SOURCE / "initial_state.json")
    assert start == TEST_START
    previous, power, duration = state
    states = []
    for day in range(TEST_START, LAST_DAY + 1):
        states.append(np.stack([previous, power, duration]))
        with np.load(SOURCE / "rolling_x100" / f"day_{day:03d}.npz") as units:
            for current in units["on"].astype(float):
                duration = duration_after(current, previous, duration)
                previous = current
            power = units["power"][-1].astype(float)
    return np.stack(states)


def init_worker(directory):
    global network, schedule_model, replay_model, states, targets, destination
    destination = Path(directory)
    states = np.load(destination / "starts.npy")
    targets = pd.read_csv(destination / "targets.csv", index_col="day", float_precision="round_trip")
    network = system()
    schedule_model, replay_model = build_models(None, network)


def solve_day(task):
    day, policy = task
    output = destination / f"{policy}_{day:03d}.csv"
    if output.exists():
        return f"{policy} {day} cached"
    state = states[day - TEST_START].copy()
    _, rows, _, record = run_day(day, targets.at[day, policy], state, schedule_model,
                                  replay_model, network, TIME_LIMIT, True)
    frame = pd.DataFrame(rows).assign(policy=policy, error=targets.at[day, "error"],
                                      ramp=targets.at[day, "ramp"])
    assert len(frame) == 24 and frame.hour.is_unique
    temporary = output.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(output)
    return f"{policy} {day}: {record['schedule_seconds']:.1f}s, gap {record['schedule_relative_gap']:.5f}"


def refine_day(task):
    day, policy = task
    output = destination / f"{policy}_{day:03d}.csv"
    before = pd.read_csv(output)
    original = before.iloc[0]
    assert original.schedule_relative_gap > .03
    state = states[day - TEST_START].copy()
    schedule, replay = build_models(None, network)
    with np.load(SOURCE / "rolling_x100" / f"day_{day:03d}.npz") as units:
        status = units["on"].astype(float).ravel()
    indices = schedule.on.indices.ravel()
    schedule.model.check(schedule.model.engine.setSolution(len(indices), indices, status))
    _, rows, _, record = run_day(day, targets.at[day, policy], state, schedule, replay, network, 300., True)
    frame = pd.DataFrame(rows).assign(policy=policy, error=targets.at[day, "error"], ramp=targets.at[day, "ramp"])
    better = record["schedule_objective"] <= original.schedule_objective
    if not better:
        frame = before.copy()
    frame["initial_gap"] = original.schedule_relative_gap
    frame["initial_objective"] = original.schedule_objective
    frame["second_gap"] = record["schedule_relative_gap"]
    frame["second_objective"] = record["schedule_objective"]
    frame["second_selected"] = better
    temporary = output.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(output)
    return f"{policy} {day}: {original.schedule_relative_gap:.4f} -> {frame.schedule_relative_gap.iloc[0]:.4f}"


def refine(directory, workers, watch):
    seen = set()
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(directory,)) as pool:
        while True:
            pending = []
            for path in sorted(directory.glob("*_???.csv")):
                if path.name in seen:
                    continue
                record = pd.read_csv(path, nrows=1).iloc[0]
                seen.add(path.name)
                if record.schedule_relative_gap > .03 and "initial_gap" not in record.index:
                    pending.append((int(record.day), record.policy))
            for report in pool.map(refine_day, pending):
                print(report, flush=True)
            if not watch or len(seen) == 3 * 276:
                break
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--partition", choices=("all", "first", "remaining"), default="all")
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    directory = DEST / "smoke" if args.smoke else DEST
    directory.mkdir(parents=True, exist_ok=True)
    if args.refine:
        refine(directory, args.workers, args.watch)
        return
    targets = design(system())
    if args.partition == "remaining":
        pd.testing.assert_frame_equal(targets, pd.read_csv(directory / "targets.csv", index_col="day"))
    else:
        targets.to_csv(directory / "targets.csv")
        np.save(directory / "starts.npy", build_states())
    print(targets.mean(), flush=True)
    subset = targets.index
    if args.partition == "first":
        subset = subset[::3]
    elif args.partition == "remaining":
        subset = subset[(subset - TEST_START) % 3 != 0]
    days = [TEST_START] if args.smoke else np.random.default_rng(20261214).permutation(subset)
    tasks = [(int(day), policy) for day in days for policy in POLICIES]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(directory,)) as pool:
        for report in pool.map(solve_day, tasks):
            print(report, flush=True)


if __name__ == "__main__":
    main()
