"""Serial timing on the reserved year. Saved benchmark data are opened only for verification."""
from itertools import product
import numpy as np
import pandas as pd

from transfer_reference import CONDITIONS, run
from transfer_inputs import MULTIPLIERS, OUT
from transfer_windows import study


def benchmark():
    rows = []
    for case, scale in product(CONDITIONS, MULTIPLIERS):
        name = f'2017_{case}_{scale}'
        for mode in ('area', 'network', 'fixed', 'adaptive'):
            args = (2017, case, scale, mode)
            if mode in ('area', 'network'):
                result = run(*args)
                with np.load(OUT / 'reference' / f'{name}.npz') as prior:
                    deviation = abs(result['loss'] - prior['area' if mode == 'area' else 'loss']).max()
            else:
                result = study(*args)
                with np.load(OUT / 'windows' / f'{name}_{mode}.npz') as prior:
                    np.testing.assert_array_equal(result['covered'], prior['covered'])
                    deviation = abs(result['estimate'] - prior['estimate']).max()
            assert deviation < 1e-5
            rows.append(dict(year=2017, case=case, scale=scale, method=mode, seconds=result['seconds'],
                             hours=result['hours'], replay_lp=result['calls'], probes=result.get('support_calls', 0),
                             maximum_difference=deviation))
            print(name, mode, round(result['seconds'], 3), flush=True)
            pd.DataFrame(rows).to_csv(OUT / 'serial.csv', index=False)


if __name__ == '__main__':
    benchmark()
