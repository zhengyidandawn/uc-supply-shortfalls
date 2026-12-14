"""Generate event profiles, cumulative ENS and historical comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analyze_reliability_evidence import BASE, OUT, ROOT, daily, delta
from plot_rts_reserve_level import BLUE, FIGURES, GRAY, GREEN, RED, plt, save, style


def profile(day):
    return pd.read_csv(BASE / 'full' / 'rolling_x100' / f'day_{day:03d}.csv')


def design():
    data = pd.read_csv(OUT / 'screen_daily.csv', index_col='day')
    figure, axes = plt.subplots(2, 1, figsize=(3.45, 3.01), sharex=True, sharey=True)
    figure.subplots_adjust(left=.155, bottom=.155, right=.98, top=.83, hspace=.43)
    for axis, day, title in zip(axes, [data.ramp.idxmax(), data.energy.idxmax()],
                                ['(a) Largest ramp', '(b) Largest ENS'], strict=True):
        frame = profile(day)
        assert len(frame) == 24
        hours = np.arange(25)
        observed, forecast = [np.r_[frame[name], frame[name].iloc[-1]] / 1000 for name in
                              ('realized_net_load_mw', 'forecast_net_load_mw')]
        axis.step(hours, observed, where='post', lw=1.3, color=BLUE, label='Actual')
        axis.step(hours, forecast, where='post', lw=1.1, color=RED, ls='--', label='Day-ahead forecast')
        axis.fill_between(hours, forecast, np.maximum(forecast, observed), color='#addbd5', step='post')
        date = pd.Timestamp('2020-01-01') + pd.Timedelta(days=int(day))
        axis.set_title(f'{title}, {date.day} {date:%B}')
        axis.set_xlim(0, 24)
        axis.set_xticks(np.arange(0, 25, 4))
        axis.set_yticks([-1, 0, 1, 2, 3])
        axis.set_ylabel('Net load (GW)')
        axis.grid(axis='y')
    axes[1].set_xlabel('Hour of day')
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc='upper center', bbox_to_anchor=(.55, 1.055))
    save(figure, 'fig_design', FIGURES)


def capture():
    data = daily('full').query("policy == 'rolling_x100'").set_index('day')
    data['realized_daily_max_surprise_mw'] = pd.read_csv(OUT / 'screen_daily.csv', index_col='day').surprise
    records = []
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.72), sharey=True)
    figure.subplots_adjust(left=.09, right=.98, bottom=.195, top=.82, wspace=.14)
    for axis, (sample, part, title) in zip(axes, [('all', data, '(a) All 276 days'),
                                                 ('drop', data.drop([116, 117]), '(b) Excluding 26–27 April')], strict=True):
        count = len(part)
        axis.axvline(28, color=GRAY, lw=.85, ls=':', zorder=1)
        for label, name, color, line, marker in [('Forecast error', 'error', GREEN, '-', 'o'),
                                                 ('Unanticipated ramp', 'surprise', BLUE, '--', 's'),
                                                 ('Observed ramp', 'ramp', RED, '-.', '^')]:
            margin = part[f'realized_daily_max_{name}_mw'] - part.target_mw
            ranked = part.loc[margin.sort_values(ascending=False, kind='stable').index]
            shares = 100 * ranked.unserved_mwh.cumsum() / ranked.unserved_mwh.sum()
            axis.step(np.arange(count + 1), np.r_[0, shares], where='post', color=color, ls=line, lw=1.4, label=label)
            axis.plot(28, shares.iloc[27], marker=marker, color=color, markersize=5.2, markeredgecolor='white',
                      markeredgewidth=.65, zorder=4)
            for percentage in (5, 10, 15, 20, 25, 50, 100):
                size = int(np.ceil(percentage * count / 100))
                records.append(dict(sample=sample, score=name, pct=percentage, days=size,
                                    events=(ranked.curtailment_hours.iloc[:size] > 0).sum(),
                                    energy_pct=shares.iloc[size - 1]))
        axis.plot([0, count], [0, 100], color=GRAY, lw=.8, ls=':', label='Random order', zorder=1)
        axis.set(xlim=(0, count), ylim=(-2, 105), xticks=[0, 28, 75, 125, 175, 225, count], xlabel='Number of days selected')
        axis.set_title(title)
        axis.grid(axis='y')
    axes[0].set_ylabel('Cumulative share of ENS (%)')
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc='upper center', bbox_to_anchor=(.52, 1.07))
    save(figure, 'fig_capture', FIGURES)
    pd.DataFrame(records).to_csv(OUT / 'fixed_counts.csv', index=False)


def timeline():
    frame = pd.concat([profile(day) for day in (116, 117)], ignore_index=True)
    figure, axes = plt.subplots(2, 1, figsize=(3.5, 2.91), sharex=True, gridspec_kw={'height_ratios': [1.55, 1.]})
    figure.subplots_adjust(left=.18, right=.965, bottom=.18, top=.82, hspace=.16)
    hours = np.arange(48)
    for column, name, color, line in [('realized_net_load_mw', 'Net load', BLUE, '-'),
                                      ('forecast_net_load_mw', 'Forecast', GRAY, '--'),
                                      ('committed_capacity_mw', 'Committed capacity', GREEN, '-')]:
        axes[0].stairs(frame[column] / 1000, np.arange(49), baseline=None, label=name, color=color, ls=line, lw=1.08)
    axes[0].set_ylabel('Power (GW)')
    axes[0].set_yticks([-1, 0, 1, 2, 3, 4])
    axes[1].bar(hours + .5, frame.unserved_mwh, color=RED, width=.86)
    axes[1].set_ylabel('ENS (MWh)')
    axes[1].set_yticks([0, 250, 500, 750])
    axes[1].set(xticks=np.arange(0, 49, 6), xticklabels=['00', '06', '12', '18', '00', '06', '12', '18', '24'])
    for axis in axes:
        axis.set_xlim(0, 48)
        axis.grid(axis='y')
        axis.axvline(24, color=GRAY, lw=.85, ls=':')
    for position, name in [(.25, '26 April'), (.75, '27 April')]:
        axes[1].text(position, -.36, name, transform=axes[1].transAxes, ha='center', va='top')
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc='upper center', bbox_to_anchor=(.54, 1.055))
    save(figure, 'fig_episode', FIGURES)


def exposure():
    data = pd.read_csv(ROOT / 'results' / 'external_residual' / 'summary.csv')
    data = data[data.convention.eq('CET') & data.period.ne('all')]
    figure, axes = plt.subplots(2, 1, figsize=(3.47, 3.12), sharex=True)
    figure.subplots_adjust(left=.185, right=.98, bottom=.11, top=.835, hspace=.43)
    for axis, (key, title, baseline, unit) in zip(axes, [('rho', '(a) Rank correlation', 0, 'Spearman’s ρ'),
                                                         ('overlap', '(b) Upper-decile overlap', 10, 'Overlap (%)')], strict=True):
        for region, name, color, marker, offset in [('DE', 'Germany', BLUE, 'o', -.11), ('AT', 'Austria', RED, 's', .11)]:
            part = data[data.region.eq(region)]
            values = part[key]
            axis.errorbar(part.period.astype(int) + offset, values,
                          yerr=[values - part[key + '_low'], part[key + '_high'] - values], fmt=marker,
                          color=color, markersize=4, capsize=2.4, lw=1.05, label=name)
        axis.axhline(baseline, color=GRAY, lw=.8, ls='--', zorder=1)
        axis.set_xticks(range(2021, 2026))
        axis.set_xlim(2020.55, 2025.45)
        axis.set_ylabel(unit)
        axis.set_title(title)
        axis.grid(axis='y')
    axes[0].set_yticks([-.4, -.2, 0., .2])
    figure.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, bbox_to_anchor=(.54, 1.05))
    save(figure, 'fig_external', FIGURES)


def uncapped():
    frame = pd.read_csv(BASE / 'security' / 'uncapped.csv')
    assert frame.initial_shed.max() < .01 and len(frame) == 7 * 276
    rows = []
    for key in ['unserved', 'operating', 'headroom']:
        wide = frame.pivot(index='day', columns='policy', values=key)
        for first, second in [('rolling', 'load20'), ('online', 'rolling')]:
            rows.append(dict(metric=key, first=first, second=second, **delta(wide[first] - wide[second])))
    pd.DataFrame(rows).to_csv(OUT / 'uncapped_intervals.csv', index=False)


if __name__ == '__main__':
    style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    design()
    capture()
    timeline()
    exposure()
    uncapped()
