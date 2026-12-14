"""Reconstruct the US evaluation sets independently from the hourly study panel."""
import hashlib
import json

import numpy as np
import pandas as pd

from analyze_results import PANEL, PREDICTIONS, RESULTS
from run_study import FEATURES, HORIZONS, LOOKBACK_DAYS, TEST_DAYS, PROTOCOL


def main():
    protocol = json.loads(PROTOCOL.read_text(encoding='utf8'))
    for file, key in [(PANEL, 'panel_sha256'), (PROTOCOL.parents[1] / 'src/run_study.py', 'analysis_script_sha256')]:
        assert hashlib.sha256(file.read_bytes()).hexdigest() == protocol[key]
    panel = pd.read_csv(PANEL, low_memory=False, parse_dates=['timestamp_utc'])
    rolling = pd.read_csv(PREDICTIONS, parse_dates=['timestamp_utc', 'window_start_utc'])
    online = pd.read_csv(RESULTS / 'adaptive_conformal_predictions.csv.gz', parse_dates=['timestamp_utc', 'window_start_utc'])
    reported = pd.read_csv(RESULTS / 'adaptive_conformal_window_metrics.csv').set_index(['region', 'horizon_h'])
    for sample in (rolling, online):
        assert not sample.duplicated(['timestamp_utc', 'region', 'horizon_h']).any()
    rows, pending = [], []
    for region, group in panel.groupby('region'):
        data = group.set_index('timestamp_utc').sort_index()
        assert data.index.is_unique and data.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all()
        start = data.index.min().normalize() + pd.Timedelta(days=LOOKBACK_DAYS)
        window = pd.Timedelta(days=TEST_DAYS)
        starts = pd.date_range(start, data.index.max() - window, freq=window)
        assert len(starts) == 24
        frame = data.loc[(data.index >= start) & (data.index < starts[-1] + window)]
        bad_features = ~np.isfinite(frame[FEATURES]).all(axis=1)
        for horizon in HORIZONS:
            target = frame[f'target_upward_net_load_ramp_{horizon}h_mw']
            bad_target = ~np.isfinite(target)
            eligible = frame.index[~(bad_features | bad_target)]
            first = eligible[eligible < start + window]
            release = first[-1] + pd.Timedelta(hours=horizon)
            waiting = eligible[(eligible >= start + window) & (eligible < release)]
            expected = eligible[eligible >= max(release, start + window)]
            assert len(first) + len(waiting) + len(expected) == len(eligible)
            samples = []
            for sample, indices in [(rolling, eligible), (online, expected)]:
                subset = sample.loc[sample.region.eq(region) & sample.horizon_h.eq(horizon)].set_index('timestamp_utc').sort_index()
                assert subset.index.equals(indices)
                assert pd.DatetimeIndex(subset.window_start_utc).equals(start + ((indices - start) // window) * window)
                np.testing.assert_allclose(subset.target_mw, target.loc[indices], rtol=0, atol=1e-7)
                samples.append(subset)
            fields = ['global_calibration', 'state_calibration']
            np.testing.assert_allclose(samples[0].loc[expected, fields], samples[1][fields], rtol=0, atol=1e-7)
            counts = reported.loc[(region, horizon)]
            assert (counts.warmup_n, counts.wait_n, counts.n) == (len(first), len(waiting), len(expected))
            rows.append(dict(region=region, horizon_h=horizon, candidates=len(frame),
                             features_only=int((bad_features & ~bad_target).sum()),
                             target_only=int((~bad_features & bad_target).sum()), both=int((bad_features & bad_target).sum()),
                             rolling=len(eligible), initial=len(first), waiting=len(waiting), scored=len(expected),
                             last_initial_utc=first[-1], release_utc=release, first_scored_utc=expected[0]))
            pending.extend(dict(region=region, horizon_h=horizon, origin_utc=stamp, release_utc=release) for stamp in waiting)
    flow = pd.DataFrame(rows)
    assert flow['rolling'].sum() == len(rolling) and flow.scored.sum() == len(online)
    flow.to_csv(RESULTS / 'origin_flow.csv', index=False)
    pd.DataFrame(pending).to_csv(RESULTS / 'origin_wait.csv', index=False)
    print(flow.groupby('horizon_h').sum(numeric_only=True).to_string())


if __name__ == '__main__':
    main()
