"""Adapt the published IEEE 30-bus data and SMARD hourly operating years."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from external_residual_load import BASE, ROOT, get_json, week


OUT = ROOT / 'results/highs/reserve_level/transfer'
PGLIB = 'https://raw.githubusercontent.com/power-grid-lib/pglib-opf/dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3/'
UC = 'https://axavier.org/UnitCommitment.jl/0.4/instances/matpower/case30/2017-01-01.json.gz'
SOURCES = {410: 'load', 411: 'load_forecast', 4359: 'residual', 4362: 'residual_forecast'}
YEARS = (2018, 2019, 2017)
CASES = ('typical', 'api')
MULTIPLIERS = (100, 140, 170)
ZONE = 'Etc/GMT-1'


def series():
    start = pd.Timestamp('2016-01-01', tz=ZONE)
    end = pd.Timestamp('2020-01-01', tz=ZONE)
    panel = pd.DataFrame(index=pd.date_range(start, end, freq='h', inclusive='left'))
    manifest = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for source, field in SOURCES.items():
            stamps = get_json(f'{BASE}/{source}/DE/index_hour.json')['timestamps']
            since = start if source == 410 else pd.Timestamp('2016-11-01', tz=ZONE)
            tasks = [('DE', source, stamp) for stamp in stamps
                     if since - pd.Timedelta(days=8) < pd.Timestamp(stamp, unit='ms', tz='UTC') < end]
            rows = []
            for records, meta in pool.map(week, tasks):
                rows.extend(records)
                manifest.append(meta)
            frame = pd.DataFrame(rows, columns=['stamp', field])
            frame.index = pd.to_datetime(frame.stamp, unit='ms', utc=True).dt.tz_convert(ZONE)
            assert frame.index.is_unique and panel.index[panel.index >= since].isin(frame.index).all()
            panel[field] = frame[field]
            print(field, len(tasks), panel.loc[since:, field].isna().sum(), flush=True)
    pd.DataFrame(manifest).to_csv(OUT / 'smard_sources.csv', index=False)
    panel.rename_axis('cet').to_csv(OUT / 'weather.csv.gz', compression={'method': 'gzip', 'mtime': 0})


def matrix(text, key):
    lines = text.split('mpc.' + key + ' = [')[1].split('];')[0].strip().splitlines()
    return np.array([[float(value) for value in line.split(';')[0].split()] for line in lines])


def adapt_network(directory):
    files = {'typical': ('pglib_opf_case30_ieee.m', PGLIB + 'pglib_opf_case30_ieee.m'),
             'api': ('pglib_opf_case30_ieee__api.m', PGLIB + 'api/pglib_opf_case30_ieee__api.m'),
             'units': ('case30.json.gz', UC)}
    content, sources = {}, []
    for key, (name, url) in files.items():
        path = directory / name
        if not path.exists():
            import requests
            response = requests.get(url, timeout=40)
            response.raise_for_status()
            path.write_bytes(response.content)
        raw = path.read_bytes()
        content[key] = json.loads(gzip.decompress(raw)) if key == 'units' else raw.decode('utf8')
        sources.append(dict(name=name, url=url, sha256=hashlib.sha256(raw).hexdigest()))
    pd.DataFrame(sources).to_csv(OUT / 'grid_sources.csv', index=False)
    buses = pd.DataFrame({'bus': np.arange(1, 31)})
    for key in CASES:
        bus = matrix(content[key], 'bus')
        np.testing.assert_array_equal(bus[:, 0], buses.bus)
        buses[key] = bus[:, 2]
    buses.to_csv(OUT / 'buses.csv', index=False)
    columns = [0, 1, 3, 5, 8]
    lines = matrix(content['typical'], 'branch')[:, columns]
    np.testing.assert_allclose(lines, matrix(content['api'], 'branch')[:, columns])
    pd.DataFrame(lines, columns=['from_bus', 'to_bus', 'reactance', 'rating', 'ratio']).to_csv(OUT / 'branches.csv', index=False)
    units = []
    for name, unit in content['units']['Generators'].items():
        low, high = np.array(unit['Production cost curve (MW)'])[[0, -1]]
        ramp = unit['Ramp up limit (MW)']
        for field in ('Ramp down limit (MW)', 'Startup limit (MW)', 'Shutdown limit (MW)'):
            assert unit[field] == ramp
        units.append(dict(name=name, bus=int(unit['Bus'][1:]), minimum=low, maximum=high, ramp=ramp,
                          min_up=unit['Minimum uptime (h)'], min_down=unit['Minimum downtime (h)'],
                          start_cost=unit['Startup costs ($)'][0], energy=unit['Production cost curve ($)'][-1] / high))
    pd.DataFrame(units).to_csv(OUT / 'units.csv', index=False)


def grid():
    units = pd.read_csv(OUT / 'units.csv')
    branches = pd.read_csv(OUT / 'branches.csv')
    identity = np.eye(30)
    mapping = identity[units.bus - 1].T
    incidence = identity[branches.from_bus.astype(int) - 1] - identity[branches.to_bus.astype(int) - 1]
    susceptance = (100 / (branches.reactance * branches.ratio.replace(0, 1))).to_numpy()
    assert np.linalg.matrix_rank(incidence) == 29 and len(units) == 6
    net = {field: units[field].to_numpy() for field in ('minimum', 'maximum', 'ramp', 'energy', 'min_up', 'min_down', 'start_cost')}
    net.update(limits=branches.rating.to_numpy(), stop_cost=np.zeros(len(units)))
    net['params'] = (csr_matrix(mapping), csr_matrix(incidence), susceptance, net['limits'], net['minimum'],
                     net['maximum'], net['ramp'], net['energy'])
    return net


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--grid-cache', type=Path, default=ROOT / 'data/raw/ieee30')
    args = parser.parse_args()
    args.grid_cache.mkdir(parents=True, exist_ok=True)
    (ROOT / 'data/raw/smard').mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    adapt_network(args.grid_cache)
    series()
