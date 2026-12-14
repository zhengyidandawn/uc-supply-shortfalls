"""Equal-budget historical selection, separate from native event detection and advance warnings."""
import numpy as np
import pandas as pd

from analyze_reliability_evidence import BASE, OUT, daily
from run_rts_deliverability import PROFILES, RTS, series
from run_rts_reserve_level import system
from screen_adequacy import deficit
from screen_depth import screen
from screen_drought import drought_mass
from screen_events import severity
from screen_flash import spells
from screen_peaks import peak_hours


def variable_generation():
    units = pd.read_csv(RTS / 'SourceData/gen.csv').set_index('GEN UID')
    totals = {}
    for name in ['WIND', 'PV', 'RTPV', 'CSP']:
        generators = units.loc[units['Unit Type'].eq(name), 'PMax MW']
        output = series(*PROFILES[name], True)[generators.index].to_numpy().clip(max=generators.to_numpy())
        totals[name] = (output.sum(axis=1).reshape(-1, 24), generators.sum())
    return totals


def profiles():
    net = system()
    actual, forecast = [(net['load'][index] - net['clean'][index]).sum(axis=1).reshape(-1, 24)
                        for index in (0, 1)]
    vre = variable_generation()
    wind, wind_capacity = vre['WIND']
    solar = vre['PV'][0] + vre['RTPV'][0]
    solar_capacity = vre['PV'][1] + vre['RTPV'][1]
    portfolio = wind + solar + vre['CSP'][0]
    demand = net['load'][0].sum(axis=1).reshape(-1, 24)
    residual = demand - portfolio
    scores = deficit(actual[90:], forecast[90:], actual[89:-1, -1])
    scores.update(screen(actual[90:]))
    scores.update({'error_' + key: value for key, value in screen(actual[90:] - forecast[90:]).items()})
    details = {**peak_hours(residual), **severity(residual),
               **drought_mass(portfolio / (wind_capacity + solar_capacity + vre['CSP'][1]))}
    for name, factors in [('wind', wind/wind_capacity), ('solar', solar/solar_capacity)]:
        details['dry_' + name], details['flash_' + name] = spells(factors)
    details['dry_both'] = details['dry_wind'] * details['dry_solar']
    measures = pd.DataFrame(details).rename_axis('day')
    measures.to_csv(OUT / 'resource_events.csv')
    for name in ('peak_50', 'peak_100', 'peak_200', 'peak_mw', 'event_order', 'drought_order', 'residual_energy'):
        scores[name] = measures.loc[90:, name].to_numpy()
    return pd.DataFrame(scores, index=pd.Index(range(90, 366), name='day')), measures.loc[90:]


def fleet(scale):
    panel = pd.read_csv(OUT / 'screen_daily.csv', index_col='day')
    available = pd.read_csv(OUT / 'availability_scores.csv').query('scale == @scale').set_index('day')
    bounds = pd.read_csv(OUT / 'transition_scores.csv').query('scale == @scale').set_index('day')
    scores = panel[['error', 'surprise', 'ramp']].copy()
    for name in ('error', 'surprise', 'ramp'):
        scores[name + '_margin'] = scores[name] - panel.ramp95 * scale / 100
    scores = scores.join(available[['hourly', 'cumulative', 'zero', 'closest', 'common', 'derated', 'unit']])
    scores = scores.join(bounds.drop(columns='scale'))
    for prefix, primary, secondary in [('nameplate', 'zero', 'closest'), ('transition', 'transition_gap', 'transition_peak')]:
        scores[prefix] = -np.argsort(np.lexsort((-scores[secondary], -scores[primary])))
    return scores


def main():
    base, measures = profiles()
    all_scores, results, native = [], [], []
    failures = pd.read_csv(BASE / 'persistent/daily.csv.gz')
    stored = daily('full')
    for scale in (100, 140, 170):
        scores = base.join(fleet(scale))
        schedule = stored.loc[stored.policy.eq(f'rolling_x{scale}')].set_index('day')
        intact = schedule.unserved_mwh
        paths = failures.loc[failures.scale.eq(scale)].pivot(index='path', columns='day', values='loss')
        assert scores.index.equals(intact.index) and scores.index.equals(paths.columns)
        assert np.isfinite(scores).all().all() and paths.shape == (384, 276)
        assert (scores.transition_gap <= intact + 1e-4).all()
        np.testing.assert_allclose(scores.error, schedule.realized_daily_max_error_mw, atol=1e-6)
        all_scores.append(scores.assign(scale=scale))
        if scale == 100:
            for label in ['hours_50', 'hours_100', 'hours_200', 'event_severity', 'drought_mass',
                          'dry_wind', 'dry_solar', 'dry_both', 'flash_wind', 'flash_solar']:
                selected = measures[label] > 0
                native.append(dict(method=label, selected=selected.sum(), hits=(intact[selected] > .01).sum(),
                                   pct=100 * intact[selected].sum() / intact.sum()))
        for condition, energy in [('intact', intact), ('persistent', paths.mean(axis=0))]:
            for name, values in scores.items():
                order = values.sort_values(ascending=False, kind='stable').index
                captured = energy.loc[order].cumsum() * 100 / energy.sum()
                for budget in [7, 14, 28, 56, 63]:
                    selected = order[:budget]
                    results.append(dict(scale=scale, condition=condition, method=name, budget=budget,
                                        pct=captured.iloc[budget-1], mean_pct=captured.iloc[:budget].mean(),
                                        intact_hits=(intact.loc[selected] > .01).sum(),
                                        mwh=energy.loc[selected].sum()))
    pd.concat(all_scores).to_csv(OUT / 'family_scores.csv')
    pd.DataFrame(native).to_csv(OUT / 'native_events.csv', index=False)
    table = pd.DataFrame(results)
    table.to_csv(OUT / 'family_capture.csv', index=False)
    subset = table.query('scale == 100 and budget == 28 and condition == "intact"')
    print(subset[['method', 'pct', 'intact_hits', 'mean_pct']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
