"""Additional window controls on the reserved year and sensitivity of reserve choices to a premium."""
from itertools import product, combinations
import numpy as np
import pandas as pd

from decision_prices import VOLL_GRID
from transfer_bounds import indicators, rank
from transfer_dispatch import plan
from transfer_reference import CONDITIONS, PATHS, run
from transfer_inputs import MULTIPLIERS, OUT


def windows():
    rows = []
    for case, scale in product(CONDITIONS, MULTIPLIERS):
        name = f'2017_{case}_{scale}'
        record = plan(2017,case,scale)
        error = np.tile(rank(indicators(record)['error']), (PATHS,1))
        window = np.load(OUT / 'windows' / f'{name}_adaptive.npz')
        selected = np.nonzero(window['covered'])[1].reshape(PATHS,37)
        for method, days, warm in [('error',error,1),('cold',selected,0)]:
            replay = run(2017,case,scale,'network',days,warm)
            with np.load(OUT / 'reference' / f'{name}.npz') as ref:
                truth = ref['loss']
            covered = np.zeros_like(truth,dtype=bool)
            covered[np.arange(PATHS)[:,None],days] = True
            estimate = np.where(covered,replay['loss'],window['bound'])
            delta = abs(truth-replay['loss'])[covered]
            rows.append(dict(case=case,scale=scale,method=method,warm=warm,maximum_error=delta.max(),
                             changed=(delta>1e-5).sum(),hours=replay['hours'],seconds=replay['seconds'],
                             captured=100*truth[covered].sum()/truth.sum(),
                             omitted=4-covered[:,rank(truth.mean(axis=0),4)].any(axis=0).sum(),
                             estimate=estimate.mean(),bias_pct=100*(estimate-truth).sum()/truth.sum()))
            print(name,method,rows[-1]['changed'],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'controls.csv',index=False)


def crossings(cost, slope):
    return [max(0.,(cost[first]-cost[second])/(slope[second]-slope[first]))
            for first, second in combinations(range(len(cost)),2)]


def choices():
    comparisons = pd.read_csv(OUT/'comparisons.csv')
    estimates = pd.read_csv(OUT/'replay.csv')
    rows = []
    for (year,case), group in comparisons.groupby(['year','case']):
        group = group.set_index('scale').loc[list(MULTIPLIERS)]
        slopes = 24*group.target.to_numpy()
        assert (np.diff(slopes)>0).all()
        for price in VOLL_GRID:
            benchmark = group.expense.to_numpy() + price*group.reference.to_numpy()
            best = np.argmin(benchmark)
            for method, alternative in estimates.query('case==@case and year==@year').groupby('method'):
                costs = group.expense.to_numpy() + price*alternative.set_index('scale').loc[list(MULTIPLIERS)].estimate.to_numpy()
                choice = np.argmin(costs)
                points = np.unique([0.,*crossings(benchmark,slopes),*crossings(costs,slopes)])
                middle = (points[1:]+points[:-1])/2
                chosen = np.argmin(costs+middle[:,None]*slopes,axis=1)
                values = benchmark + points[:,None]*slopes
                regret = values-values.min(axis=1)[:,None]
                worst = max(regret[range(len(chosen)),chosen].max(initial=0),
                            regret[1:][range(len(chosen)),chosen].max(initial=0))
                switch = min(crossings(benchmark,slopes)[1:]) if best==2 else 0.
                estimated = min(crossings(costs,slopes)[1:]) if choice==2 else 0.
                rows.append(dict(year=year,case=case,price=price,method=method,full=MULTIPLIERS[best],
                                 choice=MULTIPLIERS[choice],loss=benchmark[choice]-benchmark[best],
                                 switch=switch,estimate=estimated,error=estimated-switch,
                                 worst_regret=worst,relative_pct=100*worst/benchmark[best]))
    pd.DataFrame(rows).to_csv(OUT/'choice.csv',index=False)


if __name__ == '__main__':
    choices()
    windows()
