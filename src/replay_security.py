"""Local single-unit loss after commitment and a like-for-like uncapped hour comparison."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from run_rts_deliverability import Dispatch, allowances
from run_rts_reserve_level import (OUTPUT, TEST_START, LAST_DAY, dispatch_bounds, load_state, system)


FOLDER = OUTPUT / "security"
POLICIES = ("rolling_x100", "rolling_x140", "rolling_x170")


def hourly_screen(task):
    policy, smoke = task
    net = system()
    replay = Dispatch(None, *net["params"], np.zeros(len(net["energy"])), recourse=True)
    maximum, ramp = net["maximum"], net["ramp"]
    transition = np.minimum(maximum, np.maximum(net["minimum"], ramp))
    replay.origin.bounds(-np.inf, maximum)
    replay.model.costs(replay.shed, 100_000)
    replay.model.costs(replay.spill, 100_000)
    replay.model.costs(replay.power, net["energy"])
    replay.model.costs(replay.up, 0)
    replay.spill.bounds(0, replay.generators_at_bus @ maximum)
    odds = np.expm1(1. / net["thermal"]["MTTF Hr"].to_numpy())
    assert (odds > 0).all()
    source = OUTPUT / "full"
    (previous, power, _), _, _ = load_state(source / "initial_state.json")
    records = []
    for day in range(TEST_START, TEST_START + 2 if smoke else LAST_DAY + 1):
        path = source / policy / f"day_{day:03d}"
        frame = pd.read_csv(path.with_suffix(".csv"))
        with np.load(path.with_suffix(".npz")) as units:
            online = units["on"].astype(float)
            dispatch = units["power"].astype(float)
        ceilings = np.tile(maximum, (24, 1))
        for hour in range(22, -1, -1):
            ceilings[hour] = np.minimum(maximum, np.where(online[hour + 1] == 0, transition, ceilings[hour + 1] + ramp))
        for hour, current in enumerate(online):
            position = day * 24 + hour
            load, clean = net["load"][0][position], net["clean"][0][position]
            replay.balance.bounds(load, load)
            replay.clean.bounds(0, clean)
            replay.shed.bounds(0, load)
            lower, upper = dispatch_bounds(net, previous, power, current, ceilings[hour], transition)
            replay.power.bounds(lower, upper)
            replay.model.solve()
            intact = float(replay.shed.values.sum())
            np.testing.assert_allclose(intact, frame.at[hour, "unserved_mwh"], rtol=0, atol=.001)
            active = np.flatnonzero(current)
            losses = []
            for unit in active:
                replay.power[unit].bounds(0, 0)
                replay.model.solve()
                losses.append(float(replay.shed.values.sum()))
                replay.power[unit].bounds(lower[unit], upper[unit])
            loss = np.asarray(losses)
            weight = odds[active]
            denominator = 1 + weight.sum()
            records.append(dict(policy=policy, day=day, hour=position, intact=intact,
                                published=frame.at[hour, "unserved_mwh"], cases=len(active),
                                positive=int((loss > .01).sum()), uniform=loss.mean(), worst=loss.max(),
                                weighted=(intact + weight @ loss) / denominator,
                                weighted_event=((intact > .01) + weight @ (loss > .01)) / denominator,
                                any_trip=1 - 1 / denominator, weighted_trip=weight @ loss / weight.sum(),
                                change_sum=loss.sum() - len(active) * intact))
            previous, power = current, dispatch[hour]
        if day % 50 == 0:
            print(policy, day, flush=True)
    summary = pd.DataFrame(records)
    suffix = "_smoke" if smoke else ""
    summary.to_csv(FOLDER / f"{policy}{suffix}.csv.gz", index=False)
    return summary.agg({"cases": "sum", "intact": "mean", "uniform": "mean", "worst": "mean",
                        "weighted": "mean", "weighted_event": "mean", "any_trip": "mean"}).to_dict()


def fixed_fleet(smoke):
    net = system()
    original = net["load"][0] - net["clean"][0]
    predicted = net["load"][1] - net["clean"][1]
    targets = allowances(original, predicted)
    fixed = np.maximum(1., .05 * net["energy"] * net["minimum"])
    base = Dispatch(None, *net["params"], fixed, recourse=False, prepare=True)
    response = Dispatch(None, *net["params"], fixed, recourse=True)
    records = []
    for day, record in targets.iloc[:2 if smoke else None].iterrows():
        start = int(day) * 24
        ramp = np.diff(original[start - 1:start + 24].sum(axis=1)).clip(min=0)
        position = start + int(np.argmax(ramp))
        previous = net["load"][0][position - 1]
        for name, target in [(f"load{int(100 * fraction):02d}", previous.sum() * fraction)
                             for fraction in (0., .05, .1, .15, .2)] + [("rolling", record.rolling_mw),
                                                                      ("online", record.online_mw)]:
            shed, state = base.solve(previous, net["clean"][0][position - 1], headroom=target)
            loss = response.solve(net["load"][0][position], net["clean"][0][position], initial=state,
                                  budget=net["maximum"].sum())
            records.append(dict(day=day, policy=name, hour=position, ramp=ramp.max(), target=target,
                                initial_shed=shed, headroom=base.last_headroom_mw,
                                operating=base.last_operating_cost, unserved=loss))
    table = pd.DataFrame(records)
    table.to_csv(FOLDER / ("uncapped_smoke.csv" if smoke else "uncapped.csv"), index=False)
    return table.groupby("policy")[["target", "initial_shed", "headroom", "operating", "unserved"]].mean()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    FOLDER.mkdir(exist_ok=True)
    if args.fixed:
        print(fixed_fleet(args.smoke))
    else:
        with ProcessPoolExecutor(max_workers=3) as pool:
            for policy, result in zip(POLICIES, pool.map(hourly_screen, [(name, args.smoke) for name in POLICIES])):
                print(policy, result, flush=True)
