"""Compare selection per history to the exact expectation under uniform date sampling."""
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parents[1] / 'results/highs/reserve_level/transfer'


def selection_gain(folder=OUT):
    timings = pd.read_csv(folder / 'serial.csv')
    windows = timings.loc[(timings.year == 2017) & (timings.method == 'adaptive')]
    assert len(windows) == 9 and not windows.duplicated(['case', 'scale']).any()
    records = []
    for row in windows.itertuples():
        name = f'{row.year}_{row.case}_{row.scale}'
        with np.load(folder / 'reference' / f'{name}.npz') as reference:
            loss = reference['loss']
        with np.load(folder / 'windows' / f'{name}_adaptive.npz') as replay:
            selected, bound, estimate = replay['covered'], replay['bound'], replay['estimate']
        histories, days = loss.shape
        count = selected.sum(axis=1)
        assert (histories, days) == (64, 365) and (count == 37).all()
        np.testing.assert_allclose(estimate[selected], loss[selected], atol=1e-5, rtol=0)
        np.testing.assert_array_equal(estimate[~selected], bound[~selected])
        assert (loss >= bound - 1e-5).all() and (loss.sum(axis=1) > 0).all()
        gap = (loss - bound).mean(axis=1)
        correction = (estimate - bound).mean(axis=1)
        uniform = count / days * gap
        advantage = correction - uniform
        path_pct = 100 * abs((estimate - loss).sum(axis=1)) / loss.sum(axis=1)
        records.append(dict(year=row.year, case=row.case, scale=row.scale, histories=histories,
                            selected_hours=24 * count.sum(), replay_hours=row.hours, full_hours=24 * loss.size,
                            gap_mwh_day=gap.mean(), correction_mwh_day=correction.mean(),
                            removed_pct=100 * correction.sum() / gap.sum(),
                            random_expected_pct=100 * uniform.sum() / gap.sum(),
                            advantage_mwh_day=advantage.mean(), paired_se=advantage.std(ddof=1) / np.sqrt(histories),
                            pooled_error_pct=100 * abs((estimate - loss).sum()) / loss.sum(),
                            history_p95_pct=np.quantile(path_pct, .95)))
    return pd.DataFrame(records)


if __name__ == '__main__':
    selection_gain().to_csv(OUT / 'selection_gain.csv', index=False)
