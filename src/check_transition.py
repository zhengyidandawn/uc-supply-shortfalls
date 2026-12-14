"""Compare production ceilings with saved dispatch at each hour across all commitments."""
import numpy as np
import pandas as pd

from analyze_reliability_evidence import BASE, OUT, blocks, daily, interval
from run_rts_reserve_level import system
from screen_transition import ceilings


def assess(network, case, policy, days, demand, indices):
    source = BASE / case
    both, rating, startup, shutdown = ceilings(network, source, policy)
    loss = np.concatenate([pd.read_csv(source / policy / f'day_{day:03d}.csv', usecols=['unserved_mwh']).unserved_mwh
                           for day in days.day])
    observed = loss.reshape(-1, 24).sum(axis=1)
    np.testing.assert_allclose(observed, days.unserved_mwh, atol=1e-5)
    values = {}
    for name, capacity in [('rating', rating), ('start', startup), ('stop', shutdown), ('both', both.sum(axis=1))]:
        gap = np.maximum(0, demand - capacity)
        assert (gap <= loss + 1e-4).all(), (case, policy, name, (gap-loss).max())
        values[name] = gap.reshape(-1, 24).sum(axis=1)
    np.testing.assert_allclose(values['rating'], days.mechanism_capacity_mwh, atol=1e-4)
    data = pd.DataFrame(values).assign(case=case, policy=policy, day=days.day.to_numpy(), observed=observed)
    row = dict(case=case, policy=policy, ens=loss.sum(), events=(days.curtailment_hours > 0).sum())
    for name, value in values.items():
        row[name] = value.sum()
        row[name+'_events'] = (value > .01).sum()
    delta = values['both'] - values['rating']
    row['gain'] = delta.sum()
    row['low_mwh'], row['high_mwh'] = interval(delta[indices].mean(axis=1))
    for sample, subset in [('all', np.arange(276)), ('early', np.arange(138)), ('late', np.arange(138, 276)),
                           ('omit', np.flatnonzero(~days.day.isin([116, 117])) )]:
        for name in ('rating', 'both'):
            row[name+'_'+sample] = 100 * values[name][subset].sum() / observed[subset].sum() if observed[subset].sum() > .01 else np.nan
    return data, row


def main():
    network = system()
    demand = (network['load'][0] - network['clean'][0]).sum(axis=1)[90*24:]
    indices = blocks(276)
    frames, rows = [], []
    for case in ('full', 'full_err050'):
        for policy, days in daily(case).groupby('policy'):
            data, measures = assess(network, case, policy, days, demand, indices)
            frames.append(data)
            rows.append(measures)
            print(case, policy, round(measures['ens'], 3), round(measures['gain'], 3), flush=True)
    assert len(rows) == 27
    pd.concat(frames).to_csv(OUT / 'transition_daily.csv', index=False)
    pd.DataFrame(rows).to_csv(OUT / 'transition_validation.csv', index=False)


if __name__ == '__main__':
    main()
