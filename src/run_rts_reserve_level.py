"""Sequential day-ahead commitment and hourly replay under alternative headroom targets.

Every trajectory uses the same solve rule: a 1% relative optimality target with a
per-schedule time limit. When the limit binds, the incumbent schedule is kept and
its final gap is recorded. All trajectories start from one shared initial state.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from rts_highs import RESULTS, THREADS, run_context
from run_rts_deliverability import Dispatch, allowances, inputs, smoke_network
from run_rts_equal_reserve import prepare_targets
from run_rts_sequential import DayAhead, duration_after
from underforecast_rule import daily_underforecast, daily_wind_forecast, wind_conditioned_allowance

OUTPUT = RESULTS / "reserve_level"
TEST_START = 90
LAST_DAY = 365
INIT_DAYS = 7
RELATIVE_GAP = .01
TIME_LIMIT = 300.
RETRY_LIMIT = 1800.
SOLVER_SEED = 28
CURTAILMENT = .01
LEVELS = (0., .6, .8, .9, 1., 1.1, 1.2, 1.4, 1.7, 2.)
SCENARIO_LEVELS = (0., .4, .5, .6, .7, .8, .9, 1., 1.2)
RULE_LEVELS = (1., 1.4, 1.7)


def level_name(level):
    return f"rolling_x{int(round(level * 100)):03d}"


def rule_name(level):
    return f"wind_rule_x{int(round(level * 100)):03d}"


def folder_name(smoke, error_scale):
    base = "smoke" if smoke else "full"
    return base if error_scale == 1 else f"{base}_err{int(round(error_scale * 100)):03d}"


def system(error_scale=1.):
    thermal, mapping, incidence, susceptance, limits, load, clean = inputs()
    if error_scale != 1:
        load = [load[0], load[0] + error_scale * (load[1] - load[0])]
        clean = [clean[0], clean[0] + error_scale * (clean[1] - clean[0])]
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
    return dict(thermal=thermal, load=load, clean=clean, limits=limits, minimum=minimum, maximum=maximum,
                ramp=ramp, energy=energy, start_cost=start_cost, stop_cost=stop_cost, min_up=min_up,
                min_down=min_down, params=params)


def policy_targets(load, clean, error_scale=1.):
    actual, forecast = load[0] - clean[0], load[1] - clean[1]
    daily = allowances(actual, forecast)
    _, trailing, _ = prepare_targets(actual, forecast, trailing_match=True)
    error = np.maximum(0, (actual.sum(axis=1) - forecast.sum(axis=1)).reshape(-1, 24).max(axis=1))
    targets = {level_name(level): daily.rolling_mw * level for level in sorted(set(LEVELS) | set(SCENARIO_LEVELS))}
    targets["online"] = daily.online_mw
    targets["trailing"] = trailing.matched_rolling_mw
    targets["oracle"] = daily.target_mw
    targets["oracle_scaled"] = daily.target_mw * daily.rolling_mw.mean() / daily.target_mw.mean()
    targets["error_oracle"] = pd.Series(error[daily.index], index=daily.index)
    wind = daily_wind_forecast(error_scale)
    rule = wind_conditioned_allowance(daily_underforecast(actual, forecast), wind, daily.index.to_numpy())
    for level in RULE_LEVELS:
        targets[rule_name(level)] = pd.Series(rule * level * daily.rolling_mw.mean() / rule.mean(), index=daily.index)
    frame = pd.DataFrame(targets)
    frame["realized_daily_max_ramp_mw"] = daily.target_mw
    assert frame.notna().all().all() and frame.ge(0).all().all()
    assert list(frame.index) == list(range(TEST_START, LAST_DAY + 1))
    return frame


def build_models(env, net):
    schedule = DayAhead(*net["params"], net["start_cost"], net["stop_cost"], net["min_up"], net["min_down"], "highs")
    schedule.model.option("random_seed", SOLVER_SEED)
    schedule.model.option("threads", int(os.environ.get("HIGHS_THREADS", THREADS)))
    schedule.model.option("mip_rel_gap", RELATIVE_GAP)
    replay = Dispatch(env, *net["params"], np.zeros(len(net["energy"])), recourse=True)
    replay.origin.bounds(-np.inf, net["maximum"])
    replay.model.costs(replay.shed, 100_000)
    replay.model.costs(replay.spill, 100_000)
    replay.model.costs(replay.power, net["energy"])
    replay.model.costs(replay.up, 0)
    return schedule, replay


def solve_schedule(schedule, load, clean, target, state, time_limit):
    previous_on, previous_power, duration = state
    started = time.perf_counter()
    retried = False
    try:
        status, plan, gap, mip_gap = schedule.solve(load, clean, target, previous_on, previous_power, duration,
                                                    time_limit=time_limit)
    except RuntimeError:
        retried = True
        status, plan, gap, mip_gap = schedule.solve(load, clean, target, previous_on, previous_power, duration,
                                                    time_limit=RETRY_LIMIT)
    engine = schedule.model.engine
    info = engine.getInfo()
    record = dict(schedule_relative_gap=float(mip_gap), schedule_seconds=time.perf_counter() - started,
                  schedule_status=engine.modelStatusToString(engine.getModelStatus()),
                  schedule_nodes=int(info.mip_node_count), schedule_objective=float(info.objective_function_value),
                  schedule_dual_bound=float(info.mip_dual_bound), schedule_retried=retried)
    return status, plan, gap, record


def dispatch_bounds(net, previous_on, previous_power, current, ceiling, transition):
    running = current * previous_on
    starting = current * (1 - previous_on)
    lower = np.maximum(net["minimum"] * current, (previous_power - net["ramp"]) * running)
    upper = np.minimum(net["maximum"] * current, (previous_power + net["ramp"]) * running + transition * starting)
    upper = np.minimum(upper, ceiling)
    np.testing.assert_array_less(lower, upper + 2e-5)
    np.testing.assert_array_less(previous_power * (1 - current), transition + 2e-5)
    return lower, np.maximum(lower, upper)


def replay_hour(replay, net, load, clean, bounds, current):
    replay.balance.bounds(load, load)
    replay.clean.bounds(0, clean)
    replay.shed.bounds(0, load)
    replay.spill.bounds(0, replay.generators_at_bus @ net["maximum"])
    replay.power.bounds(*bounds)
    replay.model.solve()
    power = replay.power.values.copy()
    shed, spill = float(replay.shed.values.sum()), float(replay.spill.values.sum())
    np.testing.assert_allclose(replay.generators_at_bus @ power + replay.clean.values + replay.shed.values
                               - replay.spill.values - replay.incidence.T @ replay.flow.values, load,
                               atol=2e-5, rtol=0)
    diagnosis = dict(unserved_lines_relaxed_mwh=np.nan, unserved_ramp_relaxed_mwh=np.nan,
                     unserved_both_relaxed_mwh=np.nan)
    if shed > CURTAILMENT:
        capacity = (net["minimum"] * current, net["maximum"] * current)
        replay.power.bounds(*capacity)
        replay.model.solve()
        diagnosis["unserved_ramp_relaxed_mwh"] = float(replay.shed.values.sum())
        replay.flow.bounds(-np.inf, np.inf)
        replay.model.solve()
        diagnosis["unserved_both_relaxed_mwh"] = float(replay.shed.values.sum())
        replay.power.bounds(*bounds)
        replay.model.solve()
        diagnosis["unserved_lines_relaxed_mwh"] = float(replay.shed.values.sum())
        replay.flow.bounds(-net["limits"], net["limits"])
    return power, shed, spill, diagnosis


def run_day(day, target, state, schedule, replay, net, time_limit, scored):
    window = slice(day * 24, (day + 1) * 24)
    load, clean = net["load"], net["clean"]
    status, plan, gap, solve_record = solve_schedule(schedule, load[1][window], clean[1][window], target, state,
                                                     time_limit)
    previous_on, previous_power, duration = state
    maximum, ramp = net["maximum"], net["ramp"]
    ceilings = np.tile(maximum, (24, 1))
    for hour in range(22, -1, -1):
        ceilings[hour] = np.where(status[hour + 1] == 0, schedule.transition, ceilings[hour + 1] + ramp).clip(max=maximum)
    rows, on_record, power_record = [], [], []
    for hour, current in enumerate(status):
        position = day * 24 + hour
        starts = np.maximum(0, current - previous_on)
        stops = np.maximum(0, previous_on - current)
        assert ((previous_on == 0) | (duration >= net["min_up"]) | (stops == 0)).all()
        assert ((previous_on == 1) | (duration >= net["min_down"]) | (starts == 0)).all()
        bounds = dispatch_bounds(net, previous_on, previous_power, current, ceilings[hour], schedule.transition)
        power, shed, spill, diagnosis = replay_hour(replay, net, load[0][position], clean[0][position], bounds, current)
        if scored:
            realized_net = float(load[0][position].sum() - clean[0][position].sum())
            forecast_net = float(load[1][position].sum() - clean[1][position].sum())
            rows.append(dict(day=day, hour=position, target_mw=target,
                realized_net_load_mw=realized_net, forecast_net_load_mw=forecast_net,
                online_units=int(current.sum()), committed_capacity_mw=float(maximum @ current),
                forecast_upward_headroom_mw=float(np.minimum(maximum * current - plan[hour], ramp).sum()),
                realized_upward_headroom_mw=float(np.minimum(maximum * current - power, ramp).sum()),
                forecast_headroom_gap_mw=float(gap[hour]), starts=float(starts.sum()),
                cost_dollars=float(net["energy"] @ power + net["start_cost"] @ starts + net["stop_cost"] @ stops),
                unserved_mwh=shed, spill_mwh=spill, **diagnosis, **solve_record))
            on_record.append(current.astype(np.uint8))
            power_record.append(power.astype(np.float32))
        duration = duration_after(current, previous_on, duration)
        previous_on, previous_power = current, power
    units = dict(on=np.array(on_record), power=np.array(power_record)) if scored else None
    return (previous_on, previous_power, duration), rows, units, solve_record


def save_state(path, state, next_day, extra=None):
    payload = {"next_day": next_day, "state": {"on": state[0].tolist(), "power": state[1].tolist(),
                                               "duration": state[2].tolist()}}
    payload.update(extra or {})
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


def load_state(path):
    saved = json.loads(path.read_text(encoding="utf-8"))
    state = tuple(np.asarray(saved["state"][key], dtype=float) for key in ("on", "power", "duration"))
    return state, int(saved["next_day"]), saved


def initialize(directory, time_limit, error_scale=1.):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "initial_state.json"
    if path.exists():
        return path
    net = system(error_scale)
    with run_context() as env:
        smoke_network(env)
        schedule, replay = build_models(env, net)
        state = (np.zeros(len(net["energy"])), np.zeros(len(net["energy"])), net["min_down"].astype(float))
        gaps = []
        for day in range(TEST_START - INIT_DAYS, TEST_START):
            state, _, _, record = run_day(day, 0., state, schedule, replay, net, time_limit, scored=False)
            gaps.append(record["schedule_relative_gap"])
            print(f"Initialization day {day}: gap {record['schedule_relative_gap']:.5f}, "
                  f"{record['schedule_seconds']:.1f}s", flush=True)
    save_state(path, state, TEST_START, {"initialization_days": [TEST_START - INIT_DAYS, TEST_START - 1],
                                         "initialization_gaps": gaps})
    return path


def run_policy(policy, directory, last_day, time_limit, resume, error_scale=1.):
    net = system(error_scale)
    targets = policy_targets(net["load"], net["clean"], error_scale)
    if policy not in targets:
        raise ValueError(f"Unknown policy {policy}")
    folder = directory / policy
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.json"
    if resume and checkpoint.exists():
        state, start_day, _ = load_state(checkpoint)
    else:
        if any(folder.glob("day_*.csv")):
            raise FileExistsError(f"{folder} already holds days; use --resume")
        state, start_day, _ = load_state(directory / "initial_state.json")
    with run_context() as env:
        smoke_network(env)
        schedule, replay = build_models(env, net)
        for day in range(start_day, last_day + 1):
            target = float(targets.at[day, policy])
            state, rows, units, record = run_day(day, target, state, schedule, replay, net, time_limit, scored=True)
            frame = pd.DataFrame(rows)
            frame.insert(2, "policy", policy)
            frame["realized_daily_max_ramp_mw"] = float(targets.at[day, "realized_daily_max_ramp_mw"])
            frame.to_csv(folder / f"day_{day:03d}.csv", index=False)
            np.savez_compressed(folder / f"day_{day:03d}.npz", **units)
            save_state(checkpoint, state, day + 1)
            print(f"{policy} day {day}: target {target:.1f} MW, gap {record['schedule_relative_gap']:.5f}, "
                  f"{record['schedule_status']}, {record['schedule_seconds']:.1f}s, "
                  f"unserved {frame.unserved_mwh.sum():.2f} MWh", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy")
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--last-day", type=int, default=LAST_DAY)
    parser.add_argument("--time-limit", type=float, default=TIME_LIMIT)
    parser.add_argument("--error-scale", type=float, default=1.)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    directory = OUTPUT / folder_name(args.smoke, args.error_scale)
    if args.list:
        levels = LEVELS if args.error_scale == 1 else SCENARIO_LEVELS
        policies = [level_name(level) for level in levels]
        if args.error_scale == 1:
            policies.extend(("online", "trailing", "oracle", "oracle_scaled", "error_oracle"))
            policies.extend(rule_name(level) for level in RULE_LEVELS)
        print(" ".join(policies))
        return
    if args.initialize:
        initialize(directory, args.time_limit, args.error_scale)
        return
    if not args.policy:
        parser.error("--policy is required")
    if not (directory / "initial_state.json").exists():
        parser.error("Run --initialize first")
    last_day = min(args.last_day, TEST_START + 1) if args.smoke else args.last_day
    run_policy(args.policy, directory, last_day, args.time_limit, args.resume, args.error_scale)


if __name__ == "__main__":
    main()
