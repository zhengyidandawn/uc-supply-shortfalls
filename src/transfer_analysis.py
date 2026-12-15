"""Matched screening, operating limits and independent replay checks on the adapted IEEE network."""
from hashlib import sha256
from itertools import product

import numpy as np
import pandas as pd

from transfer_bounds import capacity_means, fixed_scores, indicators, path_scores, rank
from transfer_dispatch import availability, network, plan
from transfer_inputs import MULTIPLIERS, OUT, ROOT, YEARS
from transfer_mechanism import decomposition
from transfer_reference import CONDITIONS, PATHS


def interval(values):
    return np.quantile(values, [.025, .975])


def share(truth, score):
    if truth.sum() < 1e-6:
        return np.nan
    return 100*truth[rank(score)].sum()/truth.sum()


def comparisons(scores, losses, year):
    generator = np.random.default_rng([20261215, year])
    weights = generator.multinomial(PATHS, np.full(PATHS, 1/PATHS), 4000) / PATHS
    histories = weights @ losses
    days = (generator.integers(365, size=(4000, 13, 1))+np.arange(30)).reshape(4000, -1)[:, :365] % 365
    daily = losses.mean(axis=0)
    results = {}
    pairs = [('error','ramp'), ('error','surprise'), ('error_hourly','ramp_hourly'),
             ('error_hourly','surprise_hourly'), ('transition','rated'), ('network','transition')]
    for sample in ('history','block'):
        truth = histories if sample == 'history' else daily[days]
        indexes = np.arange(4000)[:, None]
        shares, errors = {}, {}
        for name, score in scores.items():
            if name not in {key for pair in pairs for key in pair}:
                continue
            values = score[None, :] if sample == 'history' else score[days]
            shares[name] = 100*truth[indexes, rank(values)].sum(axis=1)/truth.sum(axis=1)
            errors[name] = abs(truth-values).mean(axis=1)
        for first, second in pairs:
            label = f'{first}_vs_{second}_{sample}'
            results[label+'_low'], results[label+'_high'] = interval(shares[first]-shares[second])
            if first in ('transition','network'):
                results[label+'_mae_low'], results[label+'_mae_high'] = interval(errors[second]-errors[first])
    return results


def engineering(truth, approximation, name, year, case, scale):
    full = truth.mean(axis=0)
    predicted = approximation.mean(axis=0)
    delta = approximation - truth
    row = dict(year=year, case=case, scale=scale, method=name, estimate=predicted.mean(),
               bias_pct=100*delta.sum()/truth.sum(), calendar_mae=abs(predicted-full).mean(),
               path_mae=abs(delta.mean(axis=1)).mean(), daily_mae=abs(delta).mean(),
               error_mcse=delta.mean(axis=1).std(ddof=1)/np.sqrt(PATHS),
               top4_missed=4-len(np.intersect1d(rank(full,4),rank(predicted,4))),
               max_daily_error=abs(predicted-full).max())
    return row


def analyze(year, case, scale):
    name = f'{year}_{case}_{scale}'
    config = dict(year=year, case=case, scale=scale)
    net, record = network(year,case), plan(year,case,scale)
    source = 'api' if case == 'stress' else case
    schedule = pd.read_csv(OUT / 'schedules' / f'{year}_{source}_{scale}.csv').query('day>=0')
    assert len(schedule)==365 and schedule.schedule_relative_gap.max() <= .01000001
    ref = np.load(OUT / 'reference' / f'{name}.npz')
    truth, intact = ref['loss'],ref['intact']
    assert truth.shape==(PATHS,365) and ref['audit_max'] < 1e-4
    expected = truth.mean(axis=0)
    means = capacity_means(net,record)
    means['network'], means['line'], basis, calls, dual = fixed_scores(net,record,True)
    scores = dict(**indicators(record),**means)
    frame = pd.DataFrame(dict(**config,day=np.arange(365),truth=expected,intact=intact,**scores))
    stats = dict(**config, reference=expected.mean(), mcse=truth.mean(axis=1).std(ddof=1)/np.sqrt(PATHS),
                 expense=record['cost_dollars'].sum()/365, target=record['target_mw'].mean(), intact=intact.sum(),
                 max_gap=schedule.schedule_relative_gap.max(), schedule_seconds=schedule.schedule_seconds.sum(),
                 full_seconds=ref['seconds'].item(), area_seconds=ref['area_time'].item(), audit=ref['audit_max'].item(),
                 full_lp=ref['calls'].item(), dual=len(dual), probes=calls, **decomposition(frame,37))
    for label, score in scores.items():
        stats[label+'_pct'] = share(expected,score)
        stats[label+'_intact_pct'] = share(intact,score)
        if label in means:
            stats[label+'_mae'] = abs(expected-score).mean()
    stats.update(comparisons(scores,truth,year))
    paths = path_scores(net,record,availability(year,PATHS,net),basis)
    assert (paths['network'] <= truth + 1e-4).all()
    alternatives = dict(full=truth, area=ref['area'], **paths)
    for rule in ('fixed','adaptive'):
        window = np.load(OUT / 'windows' / f'{name}_{rule}.npz')
        np.testing.assert_allclose(paths['network'],window['bound'],atol=1e-6)
        chosen = window['covered']
        assert (chosen.sum(axis=1)==37).all()
        indices = rank(means['network']) if rule=='fixed' else rank(paths['network'])
        assert chosen[np.arange(PATHS)[:,None],indices].all()
        delta = abs(truth-window['exact'])[chosen]
        stats[rule+'_max'] = delta.max()
        stats[rule+'_check'] = (delta > 1e-5).sum()
        stats[rule+'_major_missed'] = 4-(chosen[:,rank(expected,4)].any(axis=0)).sum()
        stats[rule+'_path_missed'] = (~np.take_along_axis(chosen,rank(truth,4),axis=1) & (np.take_along_axis(truth,rank(truth,4),axis=1)>1e-6)).sum()
        stats[rule+'_path_count'] = (np.take_along_axis(truth,rank(truth,4),axis=1)>1e-6).sum()
        stats[rule+'_major_energy_pct'] = 100*truth[:,rank(expected,4)][chosen[:,rank(expected,4)]].sum()/truth[:,rank(expected,4)].sum()
        stats[rule+'_captured'] = 100*truth[chosen].sum()/truth.sum()
        for field in ('seconds','hours','calls'):
            stats[rule+'_'+field] = window[field].item()
        alternatives[rule+'_only'] = window['exact']
        alternatives[rule] = window['estimate']
    records = [engineering(truth,values,method,year,case,scale) for method,values in alternatives.items()]
    return stats,records,frame


def main():
    for line in (OUT / 'frozen.sha256').read_text().splitlines():
        digest, name = line.split()
        content = (ROOT/name).read_bytes()
        assert digest in (sha256(content).hexdigest(),sha256(content.replace(b'\r\n',b'\n')).hexdigest()), name
    rows, experiments, daily = [], [], []
    for args in product(sorted(YEARS), CONDITIONS, MULTIPLIERS):
        stats, measures, series = analyze(*args)
        rows.append(stats)
        experiments.extend(measures)
        daily.append(series)
        print(*args, round(stats['fraction'],2), stats['adaptive_check'],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'comparisons.csv',index=False)
    pd.DataFrame(experiments).to_csv(OUT/'replay.csv',index=False)
    pd.concat(daily).to_csv(OUT/'scores.csv.gz',index=False,compression=dict(method='gzip',mtime=0))


if __name__ == '__main__':
    main()
