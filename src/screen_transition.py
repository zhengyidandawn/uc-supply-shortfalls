"""Upper bounds on available production from commitment alone, before redispatch."""
import numpy as np
import pandas as pd

from analyze_reliability_evidence import BASE, OUT
from check_capacity_screen import cumulative_distribution, expected_gap
from run_rts_reserve_level import load_state, system


def ceilings(net, source, policy):
    state, first_day, _ = load_state(source / 'initial_state.json')
    assert first_day == 90
    statuses = []
    for day in range(90, 366):
        with np.load(source / policy / f'day_{day:03d}.npz') as record:
            statuses.append(record['on'].astype(bool))
    online = np.vstack(statuses)
    rating, ramp = net['maximum'], net['ramp']
    transition = np.minimum(rating, np.maximum(net['minimum'], ramp))
    bound = online * rating
    previous = state[0].astype(bool)
    previous_bound = previous * rating
    for hour, status in enumerate(online):
        bound[hour] = np.minimum(bound[hour], np.where(previous, previous_bound + ramp, transition))
        previous, previous_bound = status, bound[hour]
    stop = online * rating
    for hour in range(len(online) - 2, -1, -1):
        stop[hour] = np.minimum(stop[hour], np.where(online[hour + 1], stop[hour + 1] + ramp, transition))
    both = np.minimum(stop, bound)
    assert (both >= net['minimum'] * online).all()
    return both, online @ rating, bound.sum(axis=1), stop.sum(axis=1)


def expected(bound, net, demand):
    ratings = np.rint(bound * 5).astype(int)
    np.testing.assert_allclose(ratings, bound * 5, atol=1e-7)
    rates = net['thermal']['FOR'].to_numpy()
    patterns = {}
    for hour, caps in enumerate(ratings):
        pattern = tuple(sorted((int(caps[unit]), float(rates[unit])) for unit in np.flatnonzero(caps)))
        patterns.setdefault(pattern, []).append(hour)
    deficit = np.empty(len(demand))
    for pattern, hours in patterns.items():
        for hour in hours:
            deficit[hour] = expected_gap(demand[hour] * 5, pattern) / 5
        cumulative_distribution.cache_clear()
    return deficit


def main():
    net = system()
    demand = (net['load'][0] - net['clean'][0]).sum(axis=1)[90*24:]
    frames = []
    for scale in (100, 140, 170):
        limits, ceiling, _, _ = ceilings(net, BASE / 'full', f'rolling_x{scale}')
        margin = demand - limits.sum(axis=1)
        deficit = expected(limits, net, demand)
        check = pd.read_csv(OUT / 'availability_scores.csv').query('scale == @scale').set_index('day')
        frame = pd.DataFrame(dict(scale=scale, transition_gap=margin.clip(min=0).reshape(-1, 24).sum(axis=1),
                                  transition_peak=margin.reshape(-1, 24).max(axis=1),
                                  transition_expected=deficit.reshape(-1, 24).sum(axis=1)), index=check.index)
        np.testing.assert_allclose((demand-ceiling).clip(min=0).reshape(-1, 24).sum(axis=1), check.zero, atol=1e-6)
        assert (frame.transition_expected + 1e-6 >= check.unit).all()
        assert (frame.transition_gap + 1e-6 >= check.zero).all()
        frames.append(frame)
        print(scale, len(frame), frame.transition_gap.sum(), flush=True)
    pd.concat(frames).to_csv(OUT / 'transition_scores.csv')


if __name__ == '__main__':
    main()
