"""Run each reduced study independently of the complete chronological benchmark."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter

import numpy as np

from transfer_bounds import apply_supports, daily, fixed_scores, prices, rank, supports
from transfer_dispatch import availability, dispatch_model, envelopes, network, plan, replay_year, windows
from transfer_inputs import MULTIPLIERS, OUT, YEARS
from transfer_reference import ALL, CONDITIONS, PATHS


def study(year, case, scale, rule, count=37, warm=1):
    net, record = network(year, case), plan(year, case, scale)
    online = record['on'].astype(bool)
    availability(year, 1, net)
    replay_year(net, record, online, online * net['maximum'], [(0, 1)], None)
    apply_supports(np.zeros((1, 1)), np.zeros((1, 6)), np.zeros((1, 6)), np.zeros(1))
    started = perf_counter()
    _, _, stop, ceiling = envelopes(net, record)
    if rule == 'fixed':
        expected, _, basis, solves, dual = fixed_scores(net, record)
        fixed = rank(expected, count)
    elif rule == 'adaptive':
        dual, solves = prices(net, ceiling)
        basis = supports(net, dual)
    else:
        raise ValueError(rule)
    live = availability(year, PATHS, net)
    replay = dispatch_model(net)
    covered = np.zeros((PATHS, 365), dtype=bool)
    bound = np.zeros_like(covered, dtype=float)
    exact = np.zeros_like(bound)
    hours, calls = 0, 0
    for path, available in enumerate(live):
        caps = ceiling * available
        caps[1:] = np.minimum(caps[1:], np.where(available[:-1], net['maximum'], net['transition']))
        caps[0] = np.minimum(caps[0], np.where(record['initial'][0], record['initial'][1] + net['ramp'], net['transition']))
        deficit = (net['demand'] - caps.sum(axis=1)).clip(min=0)
        apply_supports(*basis, caps, deficit)
        bound[path] = daily(deficit)
        indices = fixed if rule == 'fixed' else rank(bound[path], count)
        covered[path, indices] = True
        intervals = windows(indices, warm)
        loss, total = replay_year(net, record, online & available, stop, intervals, replay)
        exact[path, indices] = loss[indices]
        calls += total
        hours += np.diff(intervals, axis=1).sum()
    estimate = np.where(covered, exact, bound)
    elapsed = perf_counter() - started
    return dict(covered=covered, bound=bound, exact=exact, estimate=estimate, seconds=elapsed, hours=hours,
                calls=calls, support_calls=solves, dual=dual)


def evaluate(task):
    year, case, scale = task
    name = f'{year}_{case}_{scale}'
    folder = OUT / 'windows'
    for rule in ('adaptive', 'fixed'):
        output = folder / f'{name}_{rule}.npz'
        if output.exists():
            continue
        result = study(year, case, scale, rule)
        np.savez_compressed(output, **result)
        print(name, rule, result['hours'], round(result['seconds'], 3), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--years', type=int, nargs='+', default=YEARS)
    args = parser.parse_args()
    (OUT / 'windows').mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(evaluate, product(args.years, CONDITIONS, MULTIPLIERS)))
