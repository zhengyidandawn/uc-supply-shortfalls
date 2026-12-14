"""Pointwise paired uncertainty for rankings, distinct from uncertainty in energy approximation."""
import numpy as np
import pandas as pd

from analyze_reliability_evidence import BASE, OUT, SEED, blocks, daily, interval


def pairs(condition):
    contrasts = [('error_margin', 'error'), ('hourly', 'error'), ('hourly', 'error_margin'),
                 ('transition', 'nameplate'), ('transition', 'hourly'), ('transition_expected', 'unit'),
                 ('transition_expected', 'hourly'), ('transition_expected', 'transition'), ('unit', 'hourly')]
    focus = 'hourly' if condition == 'intact' else 'transition_expected'
    peers = ['adequacy', 'positive_energy', 'depth_LID', 'depth_HMD', 'peak_100', 'event_order', 'drought_order',
             'error_depth_ID', 'error_depth_MBD', 'error_depth_EXD', 'error_depth_ERLD', 'error_depth_LID',
             'error_depth_HMD', 'error_depth_DQ', 'error_depth_RTD']
    return contrasts + [(focus, peer) for peer in peers]


def ranking_comparisons(scores, losses, scale, condition, draws, indices):
    energy = losses.mean(axis=0)
    reweighted = energy[indices]
    total = reweighted.sum(axis=1)
    valid = total > .01
    totals = losses.sum(axis=1)[draws].sum(axis=1) if draws is not None else None
    contrasts = pairs(condition)
    original, calendar, histories = {}, {}, {}
    for name in sorted(set(sum(contrasts, ()))):
        score = scores[name].to_numpy()
        ordered = np.argsort(-score, kind='stable')[:28]
        original[name] = 100 * energy[ordered].sum() / energy.sum()
        order = np.argsort(-score[indices], kind='stable', axis=1)[:, :28]
        picked = np.take_along_axis(reweighted, order, axis=1).sum(axis=1)
        calendar[name] = 100 * picked[valid] / total[valid]
        if totals is not None:
            histories[name] = 100 * losses[:, ordered].sum(axis=1)[draws].sum(axis=1) / totals
    for first, second in contrasts:
        low, high = interval(calendar[first] - calendar[second])
        row = dict(scale=scale, condition=condition, first=first, second=second, valid=valid.sum(),
                   difference=original[first]-original[second], block_low=low, block_high=high)
        if totals is not None:
            row['path_low'], row['path_high'] = interval(histories[first] - histories[second])
        yield row


def approximation(scores, paths, scale, indices, draws):
    mean = paths.mean(axis=0)
    reference = paths.mean(axis=1)[draws].mean(axis=1)
    delta = (scores.transition_expected - scores.unit).to_numpy()
    lo, hi = interval(delta[indices].mean(axis=1))
    reduction = np.abs(mean - scores.unit.to_numpy()) - np.abs(mean - scores.transition_expected.to_numpy())
    day_lower, day_upper = interval(reduction[indices].mean(axis=1))
    counts = np.array([np.bincount(sample, minlength=len(paths)) for sample in draws])
    resampled = (counts @ paths) / len(paths)
    matched = abs(resampled - scores.unit.to_numpy()) - abs(resampled - scores.transition_expected.to_numpy())
    path_lower, path_upper = interval(matched.mean(axis=1))
    for name in ['zero', 'transition_gap', 'common', 'unit', 'transition_expected']:
        estimate = scores[name].to_numpy()
        difference = mean - estimate
        lower, upper = interval(reference - estimate.mean())
        yield dict(scale=scale, method=name, observed=mean.mean(), estimated=estimate.mean(),
                   mean_shortfall=difference.mean(), absolute_error=np.abs(difference).mean(),
                   average_low=lower, average_high=upper, transition_gain=delta.mean(), gain_low=lo, gain_high=hi,
                   mae_reduction=reduction.mean(), mae_day_low=day_lower, mae_day_high=day_upper,
                   mae_path_low=path_lower, mae_path_high=path_upper)


def main():
    scores = pd.read_csv(OUT / 'family_scores.csv')
    failures = pd.read_csv(BASE / 'persistent/daily.csv.gz')
    schedules = daily('full')
    indices = blocks(276)
    draws = np.random.default_rng(SEED).integers(384, size=(4000, 384))
    contrasts, errors = [], []
    for scale, frame in scores.groupby('scale'):
        frame = frame.set_index('day')
        original = schedules.loc[schedules.policy.eq(f'rolling_x{scale}')].set_index('day')
        paths = failures.loc[failures.scale.eq(scale)].pivot(index='path', columns='day', values='loss')
        assert original.index.equals(frame.index) and paths.columns.equals(frame.index)
        for condition, losses, repeats in [('intact', original.unserved_mwh.to_numpy()[None, :], None),
                                           ('persistent', paths.to_numpy(), draws)]:
            contrasts.extend(ranking_comparisons(frame, losses, scale, condition, repeats, indices))
        errors.extend(approximation(frame, paths.to_numpy(), scale, indices, draws))
    result = pd.DataFrame(contrasts)
    result.to_csv(OUT / 'paired_screens.csv', index=False)
    pd.DataFrame(errors).to_csv(OUT / 'outage_approximation.csv', index=False)
    print(result.query('scale == 100 and (second in ["error", "error_margin", "hourly", "unit", "adequacy", "positive_energy"])').round(3).to_string(index=False))


if __name__ == '__main__':
    main()
