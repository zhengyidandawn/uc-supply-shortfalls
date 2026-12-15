"""Separate selection changes from loss corrections at the two ends of a scheduled run."""
import numpy as np
import pandas as pd

from analyze_reliability_evidence import BASE
from run_rts_reserve_level import load_state, system
from screen_transition import expected
from transfer_inputs import MULTIPLIERS, OUT


def decomposition(data, count):
    loss = data.truth.to_numpy()
    error = {label: np.abs(loss - data[label].to_numpy()) for label in ('rated', 'start', 'stop', 'transition')}
    first, final = [np.argsort(-data[label].to_numpy(), kind='stable')[:count] for label in ('rated', 'transition')]
    kept = np.intersect1d(first, final)
    first_only, last_only = np.setdiff1d(first, kept), np.setdiff1d(final, kept)
    correction = error['rated'] - error['transition']
    start = (correction + error['stop'] - error['start']) / 2
    results = dict(swaps=len(last_only), gain_pp=100*(loss[last_only].sum()-loss[first_only].sum())/loss.sum(),
                   startup=start.mean(), shutdown=(correction-start).mean(), kept_gain=correction[kept].sum()/len(data),
                   changed_gain=correction[np.union1d(first_only,last_only)].sum()/len(data),
                   other_gain=correction[np.setdiff1d(np.arange(len(loss)),np.union1d(first, final))].sum()/len(data))
    for label, values in error.items():
        results[label] = values.mean()
    results['fraction'] = 100 * correction.mean()/error['rated'].mean()
    results['rated_share'] = 100 * loss[first].sum()/loss.sum()
    results['transition_share'] = 100 * loss[final].sum()/loss.sum()
    results['energy_added'] = (data.transition-data.rated).mean()
    results['share_added_on_initial'] = 100*(data.transition-data.rated).iloc[first].sum()/(data.transition-data.rated).sum()
    return results


def rts():
    net = system()
    days = np.arange(90, 366)
    demand = (net['load'][0] - net['clean'][0]).sum(axis=1)[90*24:]
    previous = load_state(BASE / 'full/initial_state.json')[0][0].astype(bool)
    rates = pd.read_csv(BASE / 'evidence/availability_scores.csv')
    check = pd.read_csv(BASE / 'evidence/transition_scores.csv')
    reference = pd.read_csv(BASE / 'persistent/daily.csv.gz')
    ramp = net['ramp']
    endpoint = np.clip(ramp, net['minimum'], net['maximum'])
    rows, daily = [], []
    for scale in MULTIPLIERS:
        online = []
        for day in days:
            with np.load(BASE / f'full/rolling_x{scale}/day_{day:03d}.npz') as record:
                online.append(record['on'].astype(bool))
        online = np.vstack(online)
        startup = online * net['maximum']
        shutdown = startup.copy()
        startup[0] = np.where(previous, startup[0], endpoint * online[0])
        for hour in range(1, len(online)):
            startup[hour] = np.minimum(startup[hour], np.where(online[hour-1], startup[hour-1]+ramp, endpoint))
        for hour in range(len(online)-2, -1, -1):
            shutdown[hour] = np.minimum(shutdown[hour], np.where(online[hour+1], shutdown[hour+1]+ramp, endpoint))
        frame = pd.DataFrame(dict(day=days, scale=scale))
        frame['truth'] = reference.query('scale == @scale').groupby('day').loss.mean().loc[days].values
        frame['rated'] = rates.query('scale == @scale').set_index('day').loc[days].unit.values
        frame['transition'] = check.query('scale == @scale').set_index('day').loc[days].transition_expected.values
        for field, bound in [('start', startup), ('stop', shutdown)]:
            frame[field] = expected(bound, net, demand).reshape(-1, 24).sum(axis=1)
            assert (frame[field] >= frame.rated - 1e-6).all() and (frame[field] <= frame.transition + 1e-6).all()
        daily.append(frame)
        rows.append(dict(scale=scale, **decomposition(frame, 28)))
        print(scale, rows[-1], flush=True)
    pd.concat(daily).to_csv(OUT / 'rts_daily.csv', index=False)
    pd.DataFrame(rows).to_csv(OUT / 'rts_attribution.csv', index=False)


if __name__ == '__main__':
    rts()
