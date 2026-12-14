"""Evaluate day-ahead scores with thresholds based exclusively on earlier scores."""
import numpy as np
import pandas as pd

from analyze_reliability_evidence import OUT


def main():
    records = pd.read_csv(OUT / 'screen_daily.csv', index_col='day')
    assert records.index.tolist() == list(range(90, 366)) and records.last_label.eq(records.index - 2).all()
    alarm_records, checks = [], []
    for signal in ['wind_margin', 'history_margin', 'forecast_ramp', 'wind_output',
                   'request_exposure', 'capacity_exposure', 'scheduled_exposure', 'minimum_spare_risk']:
        values = records[signal]
        sample = records.iloc[138:]
        for window in [0, 30, 60, 90, 138]:
            cutoff = (values.shift(1).rolling(window).quantile(.90).loc[sample.index] if window
                      else pd.Series(values.iloc[:138].quantile(.90), index=sample.index))
            assert cutoff.notna().all()
            issued = values.loc[sample.index].gt(cutoff)
            hits = (issued & sample.events).sum()
            checks.append(dict(signal=signal, window=window, alarms=issued.sum(), hits=hits,
                               false_alarms=issued.sum()-hits, missed=sample.events.sum()-hits,
                               share=100 * sample.loc[issued, 'energy'].sum()/sample.energy.sum(),
                               precision=hits / issued.sum() if issued.sum() else np.nan,
                               recall=hits / sample.events.sum()))
            alarm_records.append(pd.DataFrame(dict(signal=signal, window=window, score=values.loc[sample.index],
                                                   threshold=cutoff, alarm=issued, event=sample.events)))
    summary = pd.DataFrame(checks)
    original = pd.read_csv(OUT / 'screen_threshold.csv', index_col='signal').loc[summary.signal.unique()]
    np.testing.assert_allclose(summary.loc[summary.window.eq(0), ['alarms', 'hits', 'share']],
                               original[['reviewed', 'detected', 'fraction']])
    pd.concat(alarm_records).to_csv(OUT / 'warning_daily.csv')
    summary.to_csv(OUT / 'warning_results.csv', index=False)
    print(summary.head().round(3).to_string(index=False))


if __name__ == '__main__':
    main()
