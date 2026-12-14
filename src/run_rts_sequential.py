from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, eye, hstack

from rts_highs import LinearModel, RESULTS, run_context
from run_rts_deliverability import Dispatch, allowances, inputs, smoke_network


def duration_after(status, previous, duration):
    return np.where(status == previous, duration + 1, 1)


class DayAhead:
    def __init__(self, mapping, incidence, susceptance, limits, minimum, maximum,
                 ramp, energy, start_cost, stop_cost, min_up, min_down, solver="highs"):
        self.model = model = LinearModel(.01)
        self.solver, self.relative_gap = solver, .01
        buses, units = mapping.shape
        hours = 24
        shape = (hours, units)
        self.on = model.variables(shape, upper=1, integer=True)
        start = model.variables(shape, upper=1, cost=start_cost)
        stop = model.variables(shape, upper=1, cost=stop_cost)
        self.power = model.variables(shape, upper=maximum, cost=energy)
        available = model.variables(shape, upper=ramp)
        self.available = available
        self.clean = model.variables((hours, buses))
        self.shed = model.variables((hours, buses), cost=100_000)
        spill = model.variables((hours, buses), upper=mapping @ maximum, cost=100_000)
        self.gap = model.variables(hours, cost=1000)
        initial_on = model.variables(units)
        initial_power = model.variables(units)
        self.initial_on, self.initial_power = initial_on, initial_power
        self.balance = []
        self.minimum, self.maximum, self.ramp = minimum, maximum, ramp
        self.min_up, self.min_down = min_up, min_down
        self.transition = transition = np.maximum(minimum, ramp).clip(max=maximum)
        branches = len(limits)
        flow_matrix = csr_matrix(incidence.multiply(susceptance[:, None]))
        self.target = []
        for hour in range(hours):
            theta = model.variables(buses, lower=-np.inf)
            theta[0].bounds(0, 0)
            flow = model.variables(branches, lower=-limits, upper=limits)
            model.rows(branches, (flow, 1), (theta, -flow_matrix), lower=0, upper=0)
            self.balance.append(model.rows(buses, (self.power[hour], mapping), (self.clean[hour], 1),
                (self.shed[hour], 1), (spill[hour], -1), (flow, -incidence.T), lower=0, upper=0))
            prev_on = initial_on if hour == 0 else self.on[hour - 1]
            prev_power = initial_power if hour == 0 else self.power[hour - 1]
            model.rows(units, (self.on[hour], 1), (prev_on, -1), (start[hour], -1), (stop[hour], 1), lower=0, upper=0)
            model.rows(units, (start[hour], 1), (self.on[hour], -1), upper=0)
            model.rows(units, (start[hour], 1), (prev_on, 1), upper=1)
            model.rows(units, (stop[hour], 1), (prev_on, -1), upper=0)
            model.rows(units, (stop[hour], 1), (self.on[hour], 1), upper=1)
            model.rows(units, (self.power[hour], 1), (prev_power, -1), (prev_on, -ramp),
                       (start[hour], -transition), upper=0)
            model.rows(units, (prev_power, 1), (self.power[hour], -1), (self.on[hour], -ramp),
                       (stop[hour], -transition), upper=0)
            model.rows(units, (self.power[hour], 1), (self.on[hour], -minimum), lower=0)
            model.rows(units, (self.power[hour], 1), (available[hour], 1), (self.on[hour], -maximum), upper=0)
            self.target.append(model.rows(1, (available[hour], 1), (self.gap[hour], 1), lower=0))
        for duration in np.unique(min_up):
            indices = np.flatnonzero(min_up == duration)
            for hour in range(hours):
                window = start[max(0, hour + 1 - duration):hour + 1, indices]
                model.rows(len(indices), (window, hstack([eye(len(indices))] * min(duration, hour + 1))),
                           (self.on[hour, indices], -1), upper=0)
        for duration in np.unique(min_down):
            indices = np.flatnonzero(min_down == duration)
            for hour in range(hours):
                window = stop[max(0, hour + 1 - duration):hour + 1, indices]
                model.rows(len(indices), (window, hstack([eye(len(indices))] * min(duration, hour + 1))),
                           (self.on[hour, indices], 1), upper=1)

    def solve(self, load, clean, target, previous_on, previous_power, duration, scip_options=None,
              mip_start=None, time_limit=None, fixed_on=None, hard_gap=False):
        self.clean.bounds(0, clean)
        self.shed.bounds(0, load)
        for hour, balance in enumerate(self.balance):
            balance.bounds(load[hour], load[hour])
            self.target[hour].bounds(target, np.inf)
        self.initial_on.bounds(previous_on, previous_on)
        self.initial_power.bounds(previous_power, previous_power)
        hours = np.arange(24)[:, None]
        on_lower = (hours + duration < self.min_up) & (previous_on == 1)
        on_upper = 1. - ((hours + duration < self.min_down) & (previous_on == 0))
        if fixed_on is not None:
            fixed_on = np.rint(np.asarray(fixed_on, dtype=float))
            if fixed_on.shape != self.on.indices.shape:
                raise ValueError("fixed_on has an incompatible shape")
            on_lower = fixed_on
            on_upper = fixed_on
        self.on.bounds(on_lower, on_upper)
        if hard_gap:
            self.gap.bounds(0., 0.)
        else:
            self.gap.bounds(0., np.inf)
        if mip_start is not None:
            solution = np.asarray(mip_start, dtype=float)
            indices = np.arange(solution.size, dtype=np.int32)
            self.model.check(self.model.engine.setSolution(solution.size, indices, solution))
        if time_limit is not None:
            self.model.option("time_limit", float(time_limit))
        try:
            gap = (self.model.solve_scip(self.relative_gap, **(scip_options or {}))
                   if self.solver == "scip" else self.model.solve(allow_limit=True))
        finally:
            if time_limit is not None:
                self.model.option("time_limit", float("inf"))
        return np.rint(self.on.values), self.power.values, self.gap.values, gap


def replay_hour(model, load, clean, previous_on, previous_power, current, shutdown_ceiling, transition):
    running = current * previous_on
    starting = current * (1 - previous_on)
    lower = np.maximum(model.minimum * current, (previous_power - model.ramp) * running)
    upper = np.minimum(model.maximum * current,
                       (previous_power + model.ramp) * running + transition * starting)
    upper = np.minimum(upper, shutdown_ceiling)
    np.testing.assert_array_less(lower, upper + 2e-5)
    np.testing.assert_array_less(previous_power * (1 - current), transition + 2e-5)
    model.power.bounds(lower, np.maximum(lower, upper))
    model.balance.bounds(load, load)
    model.clean.bounds(0, clean)
    model.shed.bounds(0, load)
    model.spill.bounds(0, model.generators_at_bus @ model.maximum)
    model.model.solve()
    power = model.power.values
    np.testing.assert_allclose(model.generators_at_bus @ power + model.clean.values + model.shed.values
                               - model.spill.values - model.incidence.T @ model.flow.values, load, atol=2e-5, rtol=0)
    return power, model.shed.values.sum(), model.spill.values.sum()


def main(smoke=False, resume=False, sensitivity_gap=None, sensitivity_days=7, solver="highs", extend=False,
         parallel_policies=False, search_seed=28):
    thermal, mapping, incidence, susceptance, limits, load, clean = inputs()
    daily = allowances(load[0] - clean[0], load[1] - clean[1])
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
    records = []
    first = int(daily.index.min())
    sensitivity = sensitivity_gap is not None
    suffix = (f"_sensitivity_{sensitivity_days}d_gap{round(sensitivity_gap * 1000):02d}"
              if sensitivity else "") + ("_smoke" if smoke else "")
    if solver != "highs":
        suffix = f"_{solver}{suffix}"
    if parallel_policies and not extend:
        suffix = f"_parallel{suffix}"
    if search_seed != 28:
        suffix = f"_seed{search_seed}{suffix}"
    checkpoint_dir = RESULTS / f"rts_sequential{suffix}_chunks"
    checkpoint_file = checkpoint_dir / "checkpoint.json"
    with run_context() as env, ThreadPoolExecutor(max_workers=2 if parallel_policies else 1) as workers:
        smoke_network(env)
        policies = ("rolling", "online")

        def models():
            schedule = DayAhead(*params, start_cost, stop_cost, min_up, min_down, solver)
            schedule.model.option("random_seed", search_seed)
            replay = Dispatch(env, *params, np.zeros(len(energy)), recourse=True)
            replay.origin.bounds(-np.inf, maximum)
            replay.model.costs(replay.shed, 100_000)
            replay.model.costs(replay.spill, 100_000)
            replay.model.costs(replay.power, energy)
            replay.model.costs(replay.up, 0)
            return schedule, replay

        shared = models()
        policy_models = {policies[0]: shared, policies[1]: models() if parallel_policies else shared}
        off = np.zeros(len(energy))
        states = {policy: (off.copy(), off.copy(), min_down.copy()) for policy in policies}
        start_day = first - 7
        if resume and checkpoint_file.exists():
            saved = json.loads(checkpoint_file.read_text(encoding="utf-8"))
            start_day = saved["next_day"]
            states = {policy: (np.asarray(saved["states"][policy]["on"]),
                               np.asarray(saved["states"][policy]["power"]),
                               np.asarray(saved["states"][policy]["duration"]))
                      for policy in policies}
        end_day = first + (2 if smoke else sensitivity_days) if smoke or (sensitivity and not extend) else int(daily.index.max()) + 1
        if extend:
            prefix_end = first + sensitivity_days
            prefix = pd.read_csv(RESULTS / f"rts_sequential{suffix}.csv.gz")
            assert set(prefix.day) == set(range(first, prefix_end))
            assert prefix.groupby(["day", "policy"]).size().eq(24).all() and len(prefix) == sensitivity_days * 48
            assert prefix.schedule_relative_gap.between(0, sensitivity_gap + 1e-8).all()
            assert prefix_end <= start_day <= end_day
        def solve_day(day, policy, state):
            schedule, replay = policy_models[policy]
            if sensitivity and day >= first:
                schedule.model.option("mip_rel_gap", sensitivity_gap)
                schedule.relative_gap = sensitivity_gap
            window = slice(day * 24, (day + 1) * 24)
            previous_on, previous_power, duration = state
            target = daily.at[day, f"{policy}_mw"] if day >= first else 0.
            print(f"Solving schedule: day {day}, {policy}", flush=True)
            status, plan, gap, mip_gap = schedule.solve(load[1][window], clean[1][window],
                target, previous_on, previous_power, duration)
            assert 0 <= mip_gap <= schedule.relative_gap + 1e-8
            ceilings = np.tile(maximum, (24, 1))
            for hour in range(22, -1, -1):
                ceilings[hour] = np.where(status[hour + 1] == 0, schedule.transition,
                                          ceilings[hour + 1] + ramp).clip(max=maximum)
            rows = []
            for hour, current in enumerate(status):
                position = day * 24 + hour
                starts = np.maximum(0, current - previous_on)
                stops = np.maximum(0, previous_on - current)
                assert ((previous_on == 0) | (duration >= min_up) | (stops == 0)).all()
                assert ((previous_on == 1) | (duration >= min_down) | (starts == 0)).all()
                power, shed, spill = replay_hour(replay, load[0][position], clean[0][position],
                    previous_on, previous_power, current, ceilings[hour], schedule.transition)
                if day >= first:
                    rows.append(dict(day=day, hour=position, policy=policy, target_mw=target,
                        forecast_upward_headroom_mw=np.minimum(maximum * current - plan[hour], ramp).sum(),
                        realized_upward_headroom_mw=np.minimum(maximum * current - power, ramp).sum(),
                        forecast_headroom_gap_mw=gap[hour], starts=starts.sum(),
                        cost_dollars=energy @ power + start_cost @ starts + stop_cost @ stops,
                        unserved_mwh=shed, spill_mwh=spill, schedule_relative_gap=mip_gap))
                duration = duration_after(current, previous_on, duration)
                previous_on, previous_power = current, power
            return (previous_on, previous_power, duration), rows

        for day in range(start_day, end_day):
            active = policies if day >= first else policies[:1]
            if parallel_policies and len(active) == 2:
                futures = [workers.submit(solve_day, day, policy, states[policy]) for policy in active]
                solved = [future.result() for future in futures]
            else:
                solved = [solve_day(day, policy, states[policy]) for policy in active]
            day_records = []
            for policy, (state, rows) in zip(active, solved):
                states[policy] = state
                day_records.extend(rows)
            if smoke:
                records.extend(day_records)
            if day < first:
                states[policies[1]] = states[policies[0]]
            elif not smoke:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(day_records).to_csv(checkpoint_dir / f"day_{day:03d}.csv", index=False)
            if not smoke:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                temporary = checkpoint_file.with_suffix(".tmp")
                temporary.write_text(json.dumps({"next_day": day + 1,
                    "states": {policy: {"on": state[0].tolist(), "power": state[1].tolist(),
                                         "duration": state[2].tolist()}
                               for policy, state in states.items()}}, separators=(",", ":")),
                    encoding="utf-8")
                temporary.replace(checkpoint_file)
            print(f"Sequential schedule: day {day}", flush=True)
    results = (pd.concat([pd.read_csv(path) for path in sorted(checkpoint_dir.glob("day_*.csv"))],
                         ignore_index=True) if not smoke else pd.DataFrame(records))
    assert results.groupby("hour").policy.nunique().eq(2).all()
    assert np.isfinite(results.select_dtypes(include="number")).all().all()
    assert len(results) == (end_day - first) * 48
    output_suffix = f"{suffix}_full" if extend else suffix
    results.to_csv(RESULTS / f"rts_sequential{output_suffix}.csv.gz", index=False, compression="gzip")
    print(results.groupby("policy")[["cost_dollars", "unserved_mwh", "spill_mwh"]].sum().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sensitivity-gap", type=float, choices=[.01, .005])
    parser.add_argument("--sensitivity-days", type=int, default=7, choices=[7, 30])
    parser.add_argument("--solver", choices=["highs", "scip"], default="highs")
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--parallel-policies", action="store_true")
    parser.add_argument("--search-seed", type=int, default=28)
    args = parser.parse_args()
    if args.smoke and args.resume:
        parser.error("--smoke and --resume are mutually exclusive")
    if args.extend and (not args.resume or args.sensitivity_gap is None):
        parser.error("--extend requires --resume and --sensitivity-gap")
    if args.parallel_policies and args.solver != "highs":
        parser.error("--parallel-policies requires HiGHS")
    if not 0 <= args.search_seed <= 2147483647 or (args.search_seed != 28 and args.solver != "highs"):
        parser.error("--search-seed requires a nonnegative HiGHS seed")
    main(args.smoke, args.resume, args.sensitivity_gap, args.sensitivity_days, args.solver, args.extend,
         args.parallel_policies, args.search_seed)
