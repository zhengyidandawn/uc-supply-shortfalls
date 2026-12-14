"""Compare alternative time resolutions for the same dispatch and review fraction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analyze_reliability_evidence import BASE, OUT, SEED, blocks, daily, interval
from run_rts_reserve_level import system


def evaluate(scores, energy, sample, metadata, resample):
    count = int(np.ceil(.1 * len(energy)))
    totals = energy.sum()
    assert totals > .01
    row = dict(**metadata, sample=sample, days=len(energy), reviewed=count, total_mwh=totals)
    for name, score in scores.items():
        ranking = np.argsort(-score, kind='stable')[:count]
        row[name] = 100 * energy[ranking].sum() / totals
        row[name + '_days'] = int((energy[ranking] > .01).sum())
    if resample:
        indices = blocks(len(energy))
        amounts = energy[indices]
        positive = amounts.sum(axis=1) > .01
        row['valid'] = positive.sum()
        shares = {}
        for name, score in scores.items():
            ranks = rankdata(-score[indices], method='ordinal', axis=1)
            shares[name] = 100 * (amounts * (ranks <= count)).sum(axis=1)[positive] / amounts.sum(axis=1)[positive]
        for reference in ('unanticipated', 'observed', 'cumulative'):
            low, high = interval(shares['error'] - shares[reference])
            row[reference + '_low'], row[reference + '_high'] = low, high
    return row


def availability(schedules):
    histories = pd.read_csv(BASE / 'persistent/daily.csv.gz')
    scored = pd.read_csv(OUT / 'capacity_daily.csv')
    draws = np.random.default_rng(SEED).integers(384, size=(4000, 384))
    results = []
    for level, scores in schedules.items():
        losses = histories.loc[histories.scale.eq(level)].pivot(index='path', columns='day', values='loss')
        assert losses.shape == (384, 276)
        capacity = scored.loc[scored.scale.eq(level)].set_index('day')
        np.testing.assert_array_equal(losses.columns, capacity.index)
        scores['outage_rates'] = capacity.observed_net.to_numpy()
        energy = losses.to_numpy()
        denominator = energy.sum(axis=1)[draws].sum(axis=1)
        shares = {}
        for name, series in scores.items():
            selected = np.argsort(-series, kind='stable')[:28]
            amounts = energy[:, selected].sum(axis=1)
            shares[name] = 100 * amounts[draws].sum(axis=1) / denominator
            low, high = interval(shares[name] - shares['error'])
            results.append(dict(scale=level, signal=name, fraction=100 * amounts.sum() / energy.sum(),
                                low=low, high=high))
    frame = pd.DataFrame(results)
    frame.to_csv(OUT / 'hourly_headroom_failures.csv', index=False)
    print(frame.round(2).to_string(index=False))


def compare(case, factor):
    network = system(factor)
    actual, forecast = [(network['load'][position] - network['clean'][position]).sum(axis=1)
                        for position in (0, 1)]
    error = (actual - forecast).reshape(-1, 24)
    unanticipated = np.diff(error, axis=1, prepend=0.)
    observed = np.diff(actual, prepend=actual[0]).reshape(-1, 24)
    days = np.arange(90, 366)
    series = {'error': error[days], 'unanticipated': unanticipated[days], 'observed': observed[days]}
    data = daily(case)
    output, deletions, schedules = [], [], {}
    for policy, subset in data[data.policy.str.startswith('rolling_x')].groupby('policy'):
        scale = int(policy[-3:]) / 100
        np.testing.assert_array_equal(subset.day, days)
        requested = subset.target_mw.to_numpy()[:, None]
        energy = subset.unserved_mwh.to_numpy()
        fields = ['day', 'hour', 'forecast_net_load_mw', 'forecast_upward_headroom_mw', 'unserved_mwh']
        hourly = pd.concat([pd.read_csv(BASE / case / policy / f'day_{day:03d}.csv', usecols=fields)
                            for day in days], ignore_index=True)
        np.testing.assert_array_equal(hourly.hour, np.arange(90 * 24, 366 * 24))
        np.testing.assert_allclose(hourly.forecast_net_load_mw, forecast[90 * 24:], atol=1e-6)
        np.testing.assert_allclose(hourly.groupby('day').unserved_mwh.sum(), energy, atol=1e-6)
        scheduled = hourly.forecast_upward_headroom_mw.to_numpy().reshape(-1, 24)
        assert scheduled.min() >= -1e-5
        for basis, reference in [('requested', requested), ('scheduled', scheduled)]:
            scores = {name: (np.maximum(values, 0) - reference).max(axis=1) for name, values in series.items()}
            scores['cumulative'] = np.maximum(series['error'] - reference, 0).sum(axis=1)
            if case == 'full' and basis == 'scheduled' and scale in (1., 1.4, 1.7):
                schedules[int(policy[-3:])] = scores
            metadata = dict(case=case, scale=scale, basis=basis)
            base_case = case == 'full' and scale == 1
            output.append(evaluate(scores, energy, 'all', metadata, base_case))
            if not base_case:
                continue
            if basis == 'requested':
                saved = pd.read_csv(OUT / 'screen_daily.csv')
                for name, field in zip(scores, ['error_margin', 'surprise_margin', 'ramp_margin', 'excess_energy']):
                    np.testing.assert_allclose(scores[name], saved[field], atol=1e-6)
            for sample, keep in [('without_pair', ~np.isin(days, [116, 117])), ('early', days < 228),
                                 ('late', days >= 228)]:
                part = {name: values[keep] for name, values in scores.items()}
                output.append(evaluate(part, energy[keep], sample, metadata, True))
            for first in days[:-29]:
                keep = (days < first) | (days >= first + 30)
                part = {name: values[keep] for name, values in scores.items()}
                deletions.append(evaluate(part, energy[keep], int(first), metadata, False))
    if schedules:
        availability(schedules)
    return output, deletions


def main():
    published, deletions = compare('full', 1.)
    improved, _ = compare('full_err050', .5)
    summary = pd.DataFrame(published + improved)
    summary.to_csv(OUT / 'hourly_headroom.csv', index=False)
    sensitivity = pd.DataFrame(deletions)
    sensitivity.to_csv(OUT / 'hourly_headroom_delete.csv', index=False)
    print(summary.loc[summary.valid.notna()].round(2).to_string(index=False))
    for basis, subset in sensitivity.groupby('basis'):
        print(basis, len(subset))
        for comparator in ['unanticipated', 'observed']:
            difference = subset.error - subset[comparator]
            print(comparator, difference.min(), difference.max(), (difference > 0).sum())


if __name__ == '__main__':
    main()
