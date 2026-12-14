"""Paired outage comparisons with fixed loading, commitments and review budget."""
import numpy as np
import pandas as pd

from analyze_reliability_evidence import BASE, OUT, SEED, blocks, interval
from check_capacity_screen import cumulative_distribution, expected_gap
from replay_persistent import SCALES
from run_rts_reserve_level import system


def score_fleet(network, scale):
    ratings = network['maximum'].astype(int)
    rates = network['thermal']['FOR'].to_numpy()
    common = np.average(rates, weights=ratings)
    vectors = {'zero': np.zeros_like(rates), 'common': np.full_like(rates, common), 'unit': rates}
    catalogs = {name: list(zip(ratings.tolist(), values.tolist())) for name, values in vectors.items()}
    rows = []
    for day in range(90, 366):
        source = BASE / 'full' / f'rolling_x{scale}' / f'day_{day:03d}'
        hourly = pd.read_csv(source.with_suffix('.csv'))
        with np.load(source.with_suffix('.npz')) as archive:
            online = archive['on'].astype(bool)
        actual = hourly.realized_net_load_mw.to_numpy()
        error = actual - hourly.forecast_net_load_mw.to_numpy()
        reference = hourly.forecast_upward_headroom_mw.to_numpy()
        gap = actual - online @ ratings
        row = dict(scale=scale, day=day, common_rate=common, hourly=(np.maximum(error, 0) - reference).max(),
                   cumulative=np.maximum(error - reference, 0).sum(), closest=gap.max(),
                   derated=np.maximum(actual - online @ (ratings * (1 - rates)), 0).sum())
        for name, units in catalogs.items():
            active = [tuple(sorted(units[index] for index in np.flatnonzero(status))) for status in online]
            row[name] = sum(expected_gap(load, pattern) for load, pattern in zip(actual, active))
        np.testing.assert_allclose(row['zero'], np.maximum(gap, 0).sum(), atol=1e-6)
        rows.append(row)
    cumulative_distribution.cache_clear()
    frame = pd.DataFrame(rows).set_index('day')
    original = pd.read_csv(OUT / 'capacity_daily.csv').query('scale == @scale').set_index('day')
    np.testing.assert_array_equal(frame.index, original.index)
    np.testing.assert_allclose(frame[['zero', 'unit']], original[['intact_gap', 'observed_net']], atol=1e-6)
    return frame


def weights(score, count, secondary=None, average=False):
    order = np.argsort(-score, axis=-1, kind='stable') if secondary is None else np.lexsort((-secondary, -score))
    chosen = np.zeros_like(score, dtype=float)
    np.put_along_axis(chosen, order[..., :count], 1., axis=-1)
    if average:
        cut = np.take_along_axis(score, order[..., count-1:count], axis=-1)
        tied = score == cut
        fraction = (count - (score > cut).sum(axis=-1, keepdims=True)) / tied.sum(axis=-1, keepdims=True)
        chosen = (score > cut) + fraction * tied
    np.testing.assert_allclose(chosen.sum(axis=-1), count)
    return chosen


def main():
    network = system()
    histories = pd.read_csv(BASE / 'persistent/daily.csv.gz')
    draws = np.random.default_rng(SEED).integers(384, size=(4000, 384))
    dates = blocks(276)
    rows, daily = [], []
    for scale in SCALES:
        scores = score_fleet(network, scale)
        paths = histories.loc[histories.scale.eq(scale)].pivot(index='path', columns='day', values='loss')
        assert paths.shape == (384, 276) and paths.columns.equals(scores.index)
        losses = paths.to_numpy()
        total = losses.sum(axis=1)[draws].sum(axis=1)
        date_loss = losses.mean(axis=0)[dates]
        amounts, resampled, shares, selected = {}, {}, {}, {}
        for name in ['hourly', 'cumulative', 'zero', 'zero_random', 'zero_margin', 'derated', 'common', 'unit']:
            score = scores[name.split('_')[0]].to_numpy()
            secondary = scores.closest.to_numpy() if name == 'zero_margin' else None
            choice = weights(score, 28, secondary, name == 'zero_random')
            scores['selected_' + name] = choice
            selected[name] = choice
            pooled = losses @ choice
            shares[name] = 100 * pooled.sum() / losses.sum()
            amounts[name] = 100 * pooled[draws].sum(axis=1) / total
            picked = weights(score[dates], 28, None if secondary is None else secondary[dates], name == 'zero_random')
            resampled[name] = 100 * (date_loss * picked).sum(axis=1) / date_loss.sum(axis=1)
        for first, second in [('cumulative', 'hourly'), ('zero', 'cumulative'), ('zero', 'hourly'),
                              ('unit', 'hourly'), ('unit', 'zero'), ('unit', 'zero_random'),
                              ('unit', 'zero_margin'), ('unit', 'derated'), ('common', 'zero'), ('unit', 'common')]:
            mc_low, mc_high = interval(amounts[first] - amounts[second])
            day_low, day_high = interval(resampled[first] - resampled[second])
            rows.append(dict(scale=scale, first=first, second=second, first_share=shares[first],
                             second_share=shares[second], difference=shares[first]-shares[second],
                             path_low=mc_low, path_high=mc_high, block_low=day_low, block_high=day_high,
                             shared_days=selected[first] @ selected[second], nonzero_days=int((scores.zero>0).sum())))
        daily.append(scores)
        print(scale, {key: round(value, 3) for key, value in shares.items()}, flush=True)
    pd.concat(daily).to_csv(OUT / 'availability_scores.csv')
    result = pd.DataFrame(rows)
    result.to_csv(OUT / 'availability_ablation.csv', index=False)
    print(result.query('scale==100').round(3).to_string(index=False))


if __name__ == '__main__':
    main()
