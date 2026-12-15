"""Chronological network replay, with a feasibility check for the uncongested economic optimum."""
import numpy as np
import pandas as pd
from numba import njit

from run_rts_deliverability import Dispatch
from run_rts_adequacy import RTS
from transfer_inputs import OUT, grid


def equipment(net):
    fleet = pd.read_csv(RTS / 'SourceData/gen.csv')
    thermal = fleet.loc[fleet['Unit Type'].isin(['CC', 'CT', 'STEAM', 'NUCLEAR'])]
    nearest = np.argmin(np.abs(net['maximum'][:, None] - thermal['PMax MW'].to_numpy()), axis=1)
    rates = thermal.iloc[nearest][['FOR', 'MTTF Hr', 'MTTR Hr']].to_numpy()
    prob, failure, repair = rates.T
    np.testing.assert_allclose(prob, repair / (repair + failure))
    change = -np.expm1(-1 / failure - 1 / repair)
    return prob, prob * change, (1 - prob) * change


@njit(cache=True)
def evolve(uniform, prob, fail, repair):
    result = np.empty(uniform.shape, dtype=np.bool_)
    for path in range(len(uniform)):
        for unit in range(len(prob)):
            result[path, 0, unit] = uniform[path, 0, unit] >= prob[unit]
            for hour in range(1, uniform.shape[1]):
                if result[path, hour - 1, unit]:
                    result[path, hour, unit] = uniform[path, hour, unit] >= fail[unit]
                else:
                    result[path, hour, unit] = uniform[path, hour, unit] < repair[unit]
    return result


def availability(year, paths, net):
    uniform = np.random.default_rng([20261215, year]).random((paths, 8760, 6))
    return evolve(uniform, *equipment(net))


def shift_factors(net):
    mapping, incidence, susceptance = net['params'][:3]
    branch = incidence.toarray() * susceptance[:, None]
    transfer = branch @ np.linalg.pinv(incidence.T @ branch, hermitian=True)
    return transfer, transfer @ mapping.toarray()


def plan(year, case, scale):
    source = 'api' if case == 'stress' else case
    with np.load(OUT / 'schedules' / f'{year}_{source}_{scale}.npz') as data:
        return {name: data[name] for name in data.files}


def network(year, case):
    net = grid()
    source = 'api' if case == 'stress' else case
    if case == 'stress':
        net['limits'] *= .5
    weights = pd.read_csv(OUT / 'buses.csv')[source].to_numpy()
    series = pd.read_csv(OUT / 'weather.csv.gz')
    period = series.loc[series.cet.str.startswith(str(year))]
    peak = series.loc[series.cet.str.startswith('2016' if year == 2017 else '2017'), 'load'].max()
    net['load'] = period.load.to_numpy()[:, None] * weights / peak
    net['clean'] = (period.load - period.residual).to_numpy()[:, None] * weights / peak
    net['demand'] = period.residual.to_numpy() * weights.sum() / peak
    assert net['demand'].min() >= 0 and (net['clean'] >= 0).all()
    net['weights'] = weights / weights.sum()
    net['ptdf'], net['shift'] = shift_factors(net)
    net['load_shift'] = net['ptdf'] @ net['weights']
    net['order'] = np.argsort(net['energy'])
    net['transition'] = np.clip(net['ramp'], net['minimum'], net['maximum'])
    assert np.all(net['minimum'] + net['ramp'] >= net['transition'])
    assert np.all(net['transition'] + net['ramp'] >= net['maximum'])
    return net


def envelopes(net, record):
    online = record['on'].astype(bool)
    before = np.vstack((record['initial'][0].astype(bool), online[:-1]))
    after = np.vstack((online[1:], np.ones((1, 6), dtype=bool)))
    rating = net['maximum'] * online
    start = np.where(before, rating, net['transition'] * online)
    stop = np.where(after, rating, net['transition'] * online)
    return rating, start, stop, np.minimum(start, stop)


def dispatch_model(net):
    replay = Dispatch(None, *net['params'], np.zeros(6), recourse=True)
    replay.origin.bounds(-np.inf, net['maximum'])
    replay.model.costs(replay.shed, 100_000)
    replay.model.costs(replay.spill, 100_000)
    replay.model.costs(replay.power, net['energy'])
    replay.model.costs(replay.up, 0)
    replay.spill.bounds(0, replay.generators_at_bus @ net['maximum'])
    return replay


@njit(cache=True)
def advance(begin, end, previous, current, ceiling, demand, minimum, ramp, transition, order, limits,
            shift, load_shift, power, losses, lower, upper, networked):
    for hour in range(begin, end):
        remainder = demand[hour]
        for unit in range(len(minimum)):
            lower[unit] = 0.
            upper[unit] = 0.
            if current[hour, unit]:
                if previous[unit]:
                    lower[unit] = max(minimum[unit], power[unit] - ramp[unit])
                    upper[unit] = min(ceiling[hour, unit], power[unit] + ramp[unit])
                else:
                    lower[unit] = minimum[unit]
                    upper[unit] = transition[unit]
                assert lower[unit] <= upper[unit] + 1e-6
            remainder -= lower[unit]
        for unit in order:
            increment = min(upper[unit] - lower[unit], max(0., remainder))
            power[unit] = lower[unit] + increment
            remainder -= increment
            previous[unit] = current[hour, unit]
        losses[hour] = max(0., remainder)
        if networked:
            if remainder < -1e-7:
                return hour
            for branch in range(len(limits)):
                flow = -(demand[hour] - losses[hour]) * load_shift[branch]
                for unit in range(len(minimum)):
                    flow += shift[branch, unit] * power[unit]
                if abs(flow) > limits[branch] + 1e-8:
                    return hour
    return end


def solve_bound(replay, net, hour, lower, upper):
    load = net['load'][hour]
    replay.balance.bounds(load, load)
    replay.clean.bounds(0, net['clean'][hour])
    replay.shed.bounds(0, load)
    replay.power.bounds(lower, np.maximum(lower, upper))
    replay.model.solve()
    return replay.power.values, replay.shed.values.sum()


def windows(days, warm):
    active = np.zeros(365, dtype=bool)
    for day in days:
        active[max(0, day - warm):day+1] = True
    edges = np.flatnonzero(np.diff(active.astype(int), prepend=0, append=0))
    return edges.reshape(-1, 2) * 24


def replay_year(net, record, online, stop, intervals, replay, strict=False):
    losses = np.zeros(8760)
    lower, upper = np.zeros(6), np.zeros(6)
    calls = 0
    for begin, end in intervals:
        if begin == 0:
            previous, power = record['initial'][0].astype(bool), record['initial'][1].copy()
        else:
            previous = online[begin-1].copy()
            power = net['minimum'] * previous
        position = begin
        while position < end:
            if strict:
                status = online[position]
                lower = status * np.maximum(net['minimum'], (power - net['ramp']) * previous)
                upper = status * np.minimum(stop[position], np.where(previous, power + net['ramp'], net['transition']))
                previous = status.copy()
            else:
                position = advance(position, end, previous, online, stop, net['demand'], net['minimum'],
                                   net['ramp'], net['transition'], net['order'], net['limits'], net['shift'],
                                   net['load_shift'], power, losses, lower, upper, replay is not None)
                if position == end:
                    break
            power[:], losses[position] = solve_bound(replay, net, position, lower, upper)
            position += 1
            calls += 1
    return losses.reshape(365, 24).sum(axis=1), calls
