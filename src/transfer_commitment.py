"""Independent calendar-year commitments; no outage or shortfall results enter scheduling."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd

from run_rts_reserve_level import build_models, run_day
from transfer_inputs import CASES, MULTIPLIERS, OUT, YEARS, ZONE, grid


def profiles(year, case):
    weather = pd.read_csv(OUT / 'weather.csv.gz')
    weather.index = pd.to_datetime(weather.cet, utc=True).dt.tz_convert(ZONE)
    peak = weather.loc['2016' if year == 2017 else '2017', 'load'].max()
    start = pd.Timestamp(f'{year}-01-01', tz=ZONE)
    window = weather.loc[start - pd.Timedelta(days=32):start + pd.Timedelta(days=365, hours=-1)]
    assert len(window) == 397 * 24 and not window.isna().any().any()
    buses = pd.read_csv(OUT / 'buses.csv')[case].to_numpy()
    actual, forecast = [window[field].to_numpy() * buses.sum() / peak for field in ('residual', 'residual_forecast')]
    def ramps(curve):
        return np.diff(curve.reshape(-1, 24)[1:], prepend=actual[23:-1:24, None], axis=1).clip(min=0)
    observed, predicted = ramps(actual), ramps(forecast)
    maximum = observed.max(axis=1)
    prediction = predicted.max(axis=1)
    residual = maximum - prediction
    rolling = np.array([max(0., prediction[day] + residual[day-31:day-1].max()) for day in range(31, len(prediction))])
    assert len(rolling) == 365
    net = grid()
    net['load'], net['clean'] = [], []
    for suffix in ('', '_forecast'):
        total = window['load' + suffix].to_numpy()
        renewable = total - window['residual' + suffix].to_numpy()
        assert min(renewable) >= 0
        net['load'].append(total[:, None] * buses / peak)
        net['clean'].append(renewable[:, None] * buses / peak)
    return net, rolling, actual[32*24-1]


def schedule_case(task):
    year, case, scale = task
    name = f'{year}_{case}_{scale}'
    directory = OUT / 'schedules'
    target = directory / (name + '.npz')
    if target.exists():
        return name + ' already scheduled'
    started = perf_counter()
    net, rolling, initial_load = profiles(year, case)
    schedule, replay = build_models(None, net)
    state = np.zeros(6), np.zeros(6), net['min_down'].astype(float)
    rows, hourly, online, power = [], [], [], []
    for day in range(-7, 365):
        request = rolling[day] * scale / 100 if day >= 0 else 0.
        if day == 0:
            initial = np.stack(state)
        state, hours, units, record = run_day(day + 32, request, state, schedule, replay, net, None, day >= 0)
        assert record['schedule_relative_gap'] <= .01000001
        rows.append(dict(day=day, target=request, **record))
        if day >= 0:
            hourly.extend(hours)
            online.append(units['on'])
            power.append(units['power'])
        if day in (0, 99, 199, 299):
            print(name, day + 1, round(perf_counter() - started, 1), 's', flush=True)
    pd.DataFrame(rows).to_csv(directory / (name + '.csv'), index=False)
    frame = pd.DataFrame(hourly)
    fields = ['target_mw', 'realized_net_load_mw', 'forecast_net_load_mw', 'forecast_upward_headroom_mw',
              'unserved_mwh', 'cost_dollars', 'unserved_lines_relaxed_mwh', 'starts', 'forecast_headroom_gap_mw']
    values = {key: frame[key].to_numpy().reshape(365, 24) for key in fields}
    np.savez_compressed(target, **values, on=np.vstack(online), power=np.vstack(power), initial=initial, initial_load=initial_load)
    return f'{name} complete, {perf_counter() - started:.1f} s'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    (OUT / 'schedules').mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for message in pool.map(schedule_case, product(YEARS, CASES, MULTIPLIERS)):
            print(message, flush=True)
