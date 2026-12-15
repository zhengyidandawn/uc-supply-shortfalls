"""Re-solve only common-state commitments that missed the target objective gap.

Keep the original 828 cases intact. A relaxation can supply a lower bound or
a candidate commitment. Each candidate is priced on the full original DC
network before acceptance, then replayed on the same realized inputs.
"""
from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.sparse import eye, hstack

from rts_highs import LinearModel
from run_common_state import DEST, POLICIES, SOURCE, TEST_START, build_states, design
from run_rts_reserve_level import RELATIVE_GAP, build_models, run_day, system

CERT = DEST / "certified"


def first_row(path):
    with path.open(newline="") as source:
        return next(csv.DictReader(source))


def jobs():
    for policy in POLICIES:
        for path in sorted(DEST.glob(f"{policy}_???.csv")):
            record = first_row(path)
            if float(record["schedule_relative_gap"]) > RELATIVE_GAP:
                yield record


def initialize(net, starts, targets):
    global network, states, requests, original, dispatch
    network, states, requests = net, starts, targets
    original, dispatch = build_models(None, network)


def transfers(net, lines):
    # Eliminate the reference angle. Each row maps a balanced vector of
    # nodal injections to flow on a retained branch.
    mapping, incidence, susceptance = net["params"][:3]
    a = incidence.toarray()[:,1:]
    ba = susceptance[:,None]*a
    factors = np.column_stack([np.zeros(len(lines)), ba[lines] @ np.linalg.inv(a.T @ ba)])
    return factors, factors @ mapping.toarray()


def relaxed(day, target, state, initial, limit, tolerance, bound, lines=()):
    """System-balance relaxation. All full-model integer points project here.

    On this fleet the full operating range fits within a one-hour ramp.
    Hence available headroom is exactly capacity minus generation, running
    units can move across their range, and only starts/stops need ramp limits.
    """
    net = network
    lo, hi, r = (net[key] for key in ("minimum", "maximum", "ramp"))
    assert np.all(hi - lo <= r)
    tr = np.minimum(hi, np.maximum(lo, r))
    up, down = net["min_up"], net["min_down"]
    assert not net["stop_cost"].any()
    prev, power, age = state
    demand = net["load"][1][day*24:day*24+24].sum(axis=1)
    residual = demand - net["clean"][1][day*24:day*24+24].sum(axis=1)
    h = np.arange(24)[:, None]
    lower = ((age + h < up) & (prev == 1)).astype(float)
    upper = 1. - ((age + h < down) & (prev == 0))
    lower[0, power > tr + 1e-6] = 1
    model = LinearModel(tolerance)
    n = len(hi)
    status = model.variables((24,n), lower, upper, integer=True)
    start = model.variables((24,n), upper=1, cost=net["start_cost"])
    generation = model.variables((24,n), upper=hi, cost=net["energy"])
    shed = model.variables(24, upper=demand, cost=100000)
    spill = model.variables(24, upper=hi.sum(), cost=100000)
    deficit = model.variables(24, cost=1000)
    if lines:
        factors, thermal = transfers(net, list(lines))
        loads = net["load"][1][day*24:day*24+24]
        supply = net["clean"][1][day*24:day*24+24]
        buses = np.flatnonzero(supply.max(axis=0)>0)
        renewable = model.variables((24,len(buses)), upper=supply[:,buses])
        caps = net["limits"][list(lines)]
    # Substituting stop[t] = start[t] + u[t-1] - u[t] in the minimum
    # downtime constraint telescopes the status terms.
    for t in range(24):
        prior = [(status[t-1], 1)] if t else []
        model.rows(n, (start[t], 1), (status[t], -1), *prior, lower=0 if t else -prev)
        model.rows(n, (generation[t], 1), (status[t], -lo), lower=0)
        model.rows(n, (generation[t], 1), (status[t], -hi), (start[t], hi-tr), upper=0)
        if t:
            j = np.flatnonzero(hi > tr)
            model.rows(len(j), (generation[t-1,j], 1), (status[t-1,j], -tr[j]),
                       (status[t,j], tr[j]-hi[j]), (start[t,j], hi[j]-tr[j]), upper=0)
        if lines:
            model.rows(1, (generation[t], 1), (renewable[t], 1), (shed[t], 1), (spill[t], -1),
                       lower=demand[t], upper=demand[t])
            # Aggregate shedding and spilling may take their most favourable
            # location for each limit, preserving a valid relaxation.
            for side in (-1, 1):
                a = side*factors
                model.rows(len(lines), (generation[t], side*thermal), (renewable[t], a[:,buses]),
                           (shed[t], a.min(axis=1)[:,None]), (spill[t], -a.max(axis=1)[:,None]),
                           upper=caps + a @ loads[t])
        else:
            model.rows(1, (generation[t], 1), (shed[t], 1), lower=residual[t])
            model.rows(1, (generation[t], 1), (spill[t], -1), upper=demand[t])
        model.rows(1, (status[t], hi), (generation[t], -1), (deficit[t], 1), lower=target)
    for periods in (up, down):
        for length in np.unique(periods):
            j = np.flatnonzero(periods == length)
            for t in range(24):
                begin = max(0, t+1-length)
                window = start[begin:t+1, j]
                term = (window, hstack([eye(len(j))]*(t+1-begin)))
                if periods is up:
                    model.rows(len(j), term, (status[t,j], -1), upper=0)
                elif begin:
                    model.rows(len(j), term, (status[begin-1,j], 1), upper=1)
                else:
                    model.rows(len(j), term, upper=1-prev[j])
    engine = model.engine
    ids = status.indices.ravel()
    model.check(engine.setSolution(ids.size, ids, initial.ravel().astype(float)))
    model.option("time_limit", float(limit))
    model.option("objective_target", float(bound / (1 - RELATIVE_GAP + 1e-6)))
    engine.run()
    info = engine.getInfo()
    answer = engine.getSolution()
    assert answer.value_valid and info.primal_solution_status == 2
    on = np.rint(np.asarray(answer.col_value)[status.indices])
    return on, float(info.mip_dual_bound), float(info.objective_function_value), int(info.mip_node_count)


def binding_lines(on, day, target, state):
    window = slice(day*24, day*24+24)
    original.solve(network["load"][1][window], network["clean"][1][window], target, *state, fixed_on=on)
    # The full model stores the branch flows directly after the voltage
    # angles in each hourly block, following the initial power variables.
    branches = len(network["limits"])
    buses = network["params"][0].shape[0]
    variables = original.model.solution[int(original.initial_power.indices[-1])+1:]
    flow = variables.reshape(24,buses+branches)[:,buses:]
    return set(np.flatnonzero((np.abs(flow) >= network["limits"]-1e-5).any(axis=0)))


def evaluate(job):
    row, seconds, tolerance, lines, extend = job
    policy = row["policy"]
    day = int(row["day"])
    target = requests.at[day, policy]
    state = states[day - TEST_START].copy()
    name = f"{policy}_{day:03d}"
    assert target == float(row["target_mw"])
    lower = float(row["schedule_dual_bound"])
    old = float(row["schedule_objective"])
    upper = old
    out = CERT / f"{name}.csv"
    pending = CERT / "work" / f"{name}.npz"
    if out.exists():
        return f"{name} already certified"
    start = time.perf_counter()
    with np.load(SOURCE / "rolling_x100" / f"day_{day:03d}.npz") as z:
        seed = z["on"].astype(float)
    if extend:
        with np.load(pending) as z:
            seed = z["on"].astype(float)
            lower = max(lower, float(z["lower"]))
            lines = sorted(set(lines) | set(z.get("branches", [])) | binding_lines(seed, day, target, state))
            if float(z["cost"]) < upper:
                upper = float(z["cost"])
    entering_bound = lower
    on, dual, candidate, nodes = relaxed(day, target, state, seed, seconds, tolerance, lower, lines)
    lower = max(lower, dual)
    window = slice(day*24, day*24+24)
    original.solve(network["load"][1][window], network["clean"][1][window], target, *state, fixed_on=on)
    cost = float(original.model.engine.getInfo().objective_function_value)
    assert cost >= candidate - 0.02, (candidate, cost)
    if upper < cost and upper < old:
        on, cost = seed, upper
    upper = min(upper, cost)
    gap = (upper-lower)/upper
    assert gap >= -1e-7, (name, lower, upper)
    elapsed = time.perf_counter() - start
    if gap <= RELATIVE_GAP:
        if cost <= old:
            frame = replay(day, policy, target, state, on)
            assert abs(frame.schedule_objective.iloc[0] - upper) < .02
        else:
            frame = pd.read_csv(DEST / out.name, float_precision="round_trip")
        frame = frame.assign(schedule_objective=upper, schedule_dual_bound=lower, schedule_relative_gap=gap,
                             schedule_nodes=nodes, schedule_status="Certified", schedule_seconds=elapsed,
                             method="expanded_bound" if extend else "transfer_bound" if lines else "balance_bound",
                             branches=" ".join(map(str, lines)), new_objective=cost, relaxed_objective=candidate,
                             new_bound=dual, entering_bound=entering_bound, previous_gap=float(row["schedule_relative_gap"]),
                             previous_objective=old, replaced=cost<=old, limit_seconds=seconds)
        if cost <= old:
            np.savez_compressed(out.with_suffix(".npz"), on=on.astype(np.uint8))
        frame.to_csv(out.with_suffix(".tmp"), index=False)
        out.with_suffix(".tmp").replace(out)
    else:
        np.savez_compressed(pending, on=on.astype(np.uint8), lower=lower, cost=cost,
                            seconds=elapsed, candidate=candidate, dual=dual, limit=seconds, branches=lines)
    return (f"{name} {elapsed:.1f}s {nodes} nodes old {old:.1f} new {cost:.1f} "
            f"network {cost-candidate:.1f} gap {gap:.6f} {'OK' if gap<=RELATIVE_GAP else 'retry'}")


def replay(day, policy, target, state, on):
    # Leave the normal status bounds in place for the original model's
    # minimum-duration check, then fix the validated binary commitment.
    previous = original.solve
    original.solve = lambda *args, **kwargs: previous(*args, fixed_on=on, **kwargs)
    try:
        _, rows, _, _ = run_day(day, target, state, original, dispatch, network, 300., True)
    finally:
        original.solve = previous
    return pd.DataFrame(rows).assign(policy=policy, error=requests.at[day, "error"], ramp=requests.at[day, "ramp"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--tolerance", type=float, default=.00999)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--lines", type=int, nargs="*", default=[])
    parser.add_argument("--extend", action="store_true", help="Add limits binding in the last full network check")
    parser.add_argument("--only", nargs="+", help="Select case stems for a follow-up solve")
    args = parser.parse_args()
    (CERT/"work").mkdir(exist_ok=True, parents=True)
    pending = [row for row in jobs() if not (CERT / f"{row['policy']}_{int(row['day']):03d}.csv").exists()]
    if args.only:
        pending = [r for r in pending if f"{r['policy']}_{int(r['day']):03d}" in args.only]
    pending.sort(key=lambda row: -float(row["schedule_relative_gap"]))
    pending = pending[:args.count]
    print(f"{len(pending)} solves, {len(set(row['day'] for row in pending))} days", flush=True)
    if not pending:
        return
    net = system()
    starts = np.load(DEST / "starts.npy")
    targets = pd.read_csv(DEST / "targets.csv", index_col="day", float_precision="round_trip")
    np.testing.assert_array_equal(starts, build_states())
    pd.testing.assert_frame_equal(targets, design(net), check_exact=True)
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(net, starts, targets)) as pool:
        futures = {pool.submit(evaluate, (r, args.seconds, args.tolerance, args.lines, args.extend)): r for r in pending}
        for result in as_completed(futures):
            try:
                print(result.result(), flush=True)
            except Exception as error:
                row = futures[result]
                print(row["day"], row["policy"], repr(error), error.__cause__, flush=True)


if __name__ == "__main__":
    main()
