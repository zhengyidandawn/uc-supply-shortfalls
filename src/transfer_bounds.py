"""Lower support functions for ENS from two-sided unit limits and line prices."""
import numpy as np
from numba import njit

from rts_highs import LinearModel
from transfer_dispatch import envelopes, equipment


def probabilities(net):
    prob = equipment(net)[0]
    states = (np.arange(2 ** len(prob))[:, None] >> np.arange(len(prob))) & 1
    mass = np.where(states, 1 - prob, prob).prod(axis=1)
    np.testing.assert_allclose(mass.sum(), 1.)
    return states, mass


def daily(values):
    return values.reshape((*values.shape[:-1], -1, 24)).sum(axis=-1)


def capacity_means(net, record):
    states, mass = probabilities(net)
    return {label: daily(np.maximum(net['demand'][:, None] - bound @ states.T, 0) @ mass)
            for label, bound in zip(('rated', 'start', 'stop', 'transition'), envelopes(net, record))}


def prices(net, ceiling):
    mapping = net['params'][0].toarray()
    flow, limits = net['ptdf'], net['limits']
    model = LinearModel(.01)
    count = len(limits)
    injection = model.variables(len(mapping), lower=-mapping @ net['maximum'])
    shed = model.variables(len(mapping), cost=1)
    balance = model.rows(1, (injection, 1), (shed, 1))
    rows = model.rows(count, (injection, flow), (shed, flow))
    patterns, assignments = np.unique(ceiling, axis=0, return_inverse=True)
    cuts = {}
    solves = 0
    for index, pattern in enumerate(patterns):
        hours = np.flatnonzero(assignments == index)
        ordered = hours[np.argsort(net['demand'][hours], kind='stable')]
        states = np.vstack((pattern, pattern * (1 - np.eye(len(pattern))[pattern > 0])))
        for hour in np.unique(ordered[[0, len(ordered)//2, -1]]):
            load = net['load'][hour]
            shed.bounds(0, load)
            balance.bounds(load.sum(), load.sum())
            rows.bounds(flow @ load - limits, flow @ load + limits)
            for available in states:
                injection.bounds(-mapping @ net['maximum'], mapping @ available + net['clean'][hour])
                model.solve()
                solves += 1
                if shed.values.sum() > 1e-8:
                    dual = np.array(model.engine.getSolution().row_dual)
                    cuts.setdefault(tuple(dual.round(8)), dual)
    model.close()
    return np.array(list(cuts.values())).reshape(-1, count+1), solves


def supports(net, dual):
    mapping = net['params'][0].toarray()
    prices_bus = dual[:, :1] + dual[:, 1:] @ net['ptdf']
    positive = prices_bus.clip(min=0)
    penalty = abs(dual[:, 1:]) @ net['limits'] + (-prices_bus).clip(min=0) @ (mapping @ net['maximum'])
    offsets = net['load'] @ prices_bus.clip(max=1).T - net['clean'] @ positive.T - penalty
    return np.ascontiguousarray(offsets), np.ascontiguousarray(positive @ mapping)


def single_line(net):
    signed = np.vstack((net['ptdf'], -net['ptdf']))
    prices_line = np.vstack((np.eye(len(net['limits'])), -np.eye(len(net['limits']))))
    dual = np.column_stack((-signed.min(axis=1), prices_line)) / np.ptp(signed, axis=1)[:, None]
    return supports(net, dual)


@njit(cache=True)
def apply_supports(offsets, weights, capacity, result):
    for hour in range(len(capacity)):
        for index in range(len(weights)):
            if offsets[hour, index] <= result[hour]:
                continue
            value = offsets[hour, index]
            for unit in range(capacity.shape[1]):
                value -= capacity[hour, unit] * weights[index, unit]
            result[hour] = max(result[hour], value)


def fixed_scores(net, record, include_single=False):
    ceiling = envelopes(net, record)[-1]
    states, mass = probabilities(net)
    dual, calls = prices(net, ceiling)
    basis = supports(net, dual)
    simple = single_line(net) if include_single else None
    fixed, single = np.zeros(365), np.zeros(365)
    for state, probability in zip(states, mass):
        available = ceiling * state
        losses = (net['demand'] - available.sum(axis=1)).clip(min=0)
        if simple is not None:
            partial = losses.copy()
            apply_supports(*simple, available, partial)
            single += probability * daily(partial)
        apply_supports(*basis, available, losses)
        fixed += probability * daily(losses)
    return fixed, single, basis, calls, dual


def path_scores(net, record, live, basis):
    ratings, _, _, ceiling = envelopes(net, record)
    result = {name: np.empty((len(live), 365)) for name in ('rated', 'transition', 'repair', 'network')}
    for path, available in enumerate(live):
        result['rated'][path] = daily((net['demand'] - (ratings * available).sum(axis=1)).clip(min=0))
        caps = ceiling * available
        result['transition'][path] = daily((net['demand'] - caps.sum(axis=1)).clip(min=0))
        caps[1:] = np.minimum(caps[1:], np.where(available[:-1], net['maximum'], net['transition']))
        caps[0] = np.minimum(caps[0], np.where(record['initial'][0], record['initial'][1] + net['ramp'], net['transition']))
        deficit = (net['demand'] - caps.sum(axis=1)).clip(min=0)
        result['repair'][path] = daily(deficit)
        apply_supports(*basis, caps, deficit)
        result['network'][path] = daily(deficit)
    return result


def rank(values, count=37):
    return np.argsort(-values, kind='stable', axis=-1)[..., :count]


def indicators(record):
    actual, forecast = record['realized_net_load_mw'], record['forecast_net_load_mw']
    errors = actual - forecast
    ramp = np.diff(actual, axis=1, prepend=np.r_[record['initial_load'], actual[:-1, -1]][:, None])
    surprise = np.diff(errors, axis=1, prepend=0.)
    metrics = {}
    for suffix, target in [('', 'target_mw'), ('_hourly', 'forecast_upward_headroom_mw')]:
        for label, values in [('error', errors), ('surprise', surprise), ('ramp', ramp)]:
            metrics[label+suffix] = (values.clip(min=0) - record[target]).max(axis=1)
    return metrics
