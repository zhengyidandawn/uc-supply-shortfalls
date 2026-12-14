"""Independent capacity-outage calculation and fixed-list comparisons with persistent replay."""
from functools import lru_cache

import numpy as np
import pandas as pd

from analyze_reliability_evidence import BASE, OUT, interval
from replay_persistent import SCALES, SEED
from run_rts_reserve_level import system


@lru_cache(maxsize=None)
def cumulative_distribution(units):
    mass = np.ones(1)
    for rating, unavailable in units:
        updated = np.zeros(len(mass) + rating)
        updated[:len(mass)] = unavailable * mass
        updated[rating:] += (1 - unavailable) * mass
        mass = updated
    assert abs(mass.sum() - 1.) < 1e-12
    levels = np.arange(len(mass))
    expected = sum(rating * (1 - unavailable) for rating, unavailable in units)
    assert abs(mass @ levels - expected) < 1e-8
    return np.cumsum(mass), np.cumsum(mass * levels)


def expected_gap(load, units):
    probability, moment = cumulative_distribution(units)
    index = min(len(probability) - 1, int(max(load, 0.)))
    return max(0., load * probability[index] - moment[index])


def scores(network, base, scale):
    ratings = network['maximum'].astype(int)
    np.testing.assert_array_equal(ratings, network['maximum'])
    units = list(zip(ratings.tolist(), network['thermal']['FOR'].tolist()))
    target = base.ramp95 * scale / 100
    table = base[['error', 'surprise', 'ramp']].sub(target, axis=0)
    actual, forecast = [(network['load'][index] - network['clean'][index]).sum(axis=1).reshape(-1, 24)
                        for index in (0, 1)]
    for day in base.index:
        with np.load(BASE / 'full' / f'rolling_x{scale}' / f'day_{day:03d}.npz') as record:
            status = record['on'].astype(bool)
        table.at[day, 'exposure'] = np.maximum(actual[day] - forecast[day] - target.at[day], 0).sum()
        table.at[day, 'intact_gap'] = np.maximum(actual[day] - status @ ratings, 0).sum()
        patterns = [tuple(sorted(units[index] for index in np.flatnonzero(hour))) for hour in status]
        for name, series in [('observed_net', actual), ('predicted_net', forecast)]:
            table.at[day, name] = sum(expected_gap(load, active) for load, active in zip(series[day], patterns))
    assert (table.observed_net + 1e-5 >= table.intact_gap).all()
    if scale == 100:
        np.testing.assert_allclose(table.intact_gap, base.realized_capacity_gap, atol=1e-6)
        np.testing.assert_allclose(table.exposure, base.excess_energy, atol=1e-6)
    return table


def main():
    base = pd.read_csv(OUT / 'screen_daily.csv', index_col='day')
    network = system()
    histories = pd.read_csv(BASE / 'persistent/daily.csv.gz')
    intact = pd.read_csv(BASE / 'persistent/intact.csv')
    reference = pd.read_csv(BASE / 'persistent/summary.csv', index_col='scale')
    comparisons, series, diagnostics = [], [], []
    draws = np.random.default_rng(SEED + 1).integers(384, size=(4000, 384))
    for scale in SCALES:
        table = scores(network, base, scale)
        series.append(table.assign(scale=scale))
        sample = histories.loc[histories.scale.eq(scale)]
        daily = sample.pivot(index='path', columns='day', values='loss')
        assert daily.shape == (384, 276) and daily.columns.equals(table.index)
        capacity = sample.groupby('path').capacity.mean()
        exact = table.observed_net.mean()
        diagnostics.append(dict(scale=scale, analytic=exact, simulation=capacity.mean(), mcse=capacity.sem(),
                                standardized=(capacity.mean() - exact) / capacity.sem()))
        intact_loss = intact.loc[intact.scale.eq(scale)].set_index('day').loss
        for outcome, residual in [('total', daily), ('net_change', daily.sub(intact_loss, axis=1))]:
            totals = residual.sum(axis=1).to_numpy()
            denominator = totals[draws].sum(axis=1)
            assert totals.sum() > 0 and (denominator > 0).all()
            pooled = {}
            for name in table:
                selected = table[name].sort_values(ascending=False, kind='stable').index[:28]
                amounts = residual[selected].sum(axis=1).to_numpy()
                percent = 100 * amounts.sum() / totals.sum()
                pooled[name] = 100 * amounts[draws].sum(axis=1) / denominator
                low, high = interval(pooled[name] - pooled['error'])
                if name in ('error', 'surprise', 'ramp') and outcome == 'total':
                    np.testing.assert_allclose(percent, reference.at[scale, name], atol=1e-7)
                comparisons.append(dict(scale=scale, outcome=outcome, score=name, pct=percent,
                                        low_vs_error=low, high_vs_error=high))
    pd.concat(series).to_csv(OUT / 'capacity_daily.csv')
    pd.DataFrame(diagnostics).to_csv(OUT / 'capacity_validation.csv', index=False)
    results = pd.DataFrame(comparisons)
    results.to_csv(OUT / 'capacity_comparison.csv', index=False)
    print(pd.DataFrame(diagnostics).round(4).to_string(index=False))
    print(results.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
