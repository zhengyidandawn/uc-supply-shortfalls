"""Full-network chronological benchmarks and a separate single-area dispatch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter, sleep

import numpy as np

from transfer_dispatch import availability, dispatch_model, envelopes, network, plan, replay_year
from transfer_inputs import CASES, MULTIPLIERS, OUT, YEARS


PATHS = 64
CONDITIONS = (*CASES, 'stress')
ALL = np.array([[0, 8760]])


def run(year, case, scale, mode, selected=None, warm=1, histories=PATHS):
    from transfer_dispatch import windows
    net = network(year, case)
    record = plan(year, case, scale)
    np.testing.assert_allclose(net['demand'], record['realized_net_load_mw'].ravel(), atol=1e-6)
    online = record['on'].astype(bool)
    stop = envelopes(net, record)[2]
    availability(year, 1, net)
    replay_year(net, record, online, stop, [(0, 1)], None)
    started = perf_counter()
    live = availability(year, histories, net)
    replay = None if mode == 'area' else dispatch_model(net)
    results = np.zeros((histories, 365))
    calls, hours = 0, 0
    for path, available in enumerate(live):
        intervals = ALL if selected is None else windows(selected[path], warm)
        losses, count = replay_year(net, record, online & available, stop, intervals, replay)
        calls += count
        hours += np.diff(intervals, axis=1).sum()
        if selected is None:
            results[path] = losses
        else:
            results[path, selected[path]] = losses[selected[path]]
    elapsed = perf_counter() - started
    return dict(loss=results, seconds=elapsed, hours=hours, calls=calls)


def evaluate(task):
    year, case, scale = task
    source = 'api' if case == 'stress' else case
    name = f'{year}_{case}_{scale}'
    output = OUT / 'reference' / (name + '.npz')
    if output.exists():
        return name + ' previously solved'
    while not (OUT / 'schedules' / f'{year}_{source}_{scale}.npz').is_file():
        sleep(10)
    net = network(year, case)
    record = plan(year, case, scale)
    online = record['on'].astype(bool)
    stop = envelopes(net, record)[2]
    replay = dispatch_model(net)
    intact, _ = replay_year(net, record, online, stop, ALL, replay)
    if case != 'stress':
        np.testing.assert_allclose(intact, record['unserved_mwh'].sum(axis=1), atol=1e-4)
    sample = online & availability(year, 1, net)[0]
    strict, _ = replay_year(net, record, sample, stop, ALL, replay, strict=True)
    fast, _ = replay_year(net, record, sample, stop, ALL, replay)
    difference = abs(fast - strict).max()
    np.testing.assert_allclose(fast, strict, atol=1e-4)
    area = run(year, case, scale, 'area')
    full = run(year, case, scale, 'network')
    np.testing.assert_allclose(full['loss'][0], strict, atol=1e-4)
    np.savez_compressed(output, **full, intact=intact, audit_max=difference, area=area['loss'], area_time=area['seconds'])
    return f"{name} {full['hours']} h, {full['calls']} LP, {full['seconds']:.3f} s, verification {difference:.3g}"


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    (OUT / 'reference').mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for message in pool.map(evaluate, product(YEARS, CONDITIONS, MULTIPLIERS)):
            print(message, flush=True)
