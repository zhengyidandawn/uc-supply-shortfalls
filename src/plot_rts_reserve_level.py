"""Figures for hourly scheduled headroom, dispatch constraints and economic choices."""
from __future__ import annotations

import argparse
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from decision_prices import VOLL_GRID

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'article' / 'ress' / 'figures'
BLUE, RED, GREEN, GRAY = '#15548a', '#be501d', '#00776c', '#525d6d'
LEVELS = ['rolling_x000', 'rolling_x060', 'rolling_x080', 'rolling_x090', 'rolling_x100', 'rolling_x110',
          'rolling_x120', 'rolling_x140', 'rolling_x170', 'rolling_x200']


def style():
    plt.rcParams.update({'font.size': 8.3, 'axes.titlesize': 8.7, 'axes.labelsize': 8.3, 'xtick.labelsize': 7.8,
                         'ytick.labelsize': 7.8, 'legend.fontsize': 8, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65,
                         'axes.titlepad': 5, 'axes.titleweight': 'semibold', 'axes.titlelocation': 'left',
                         'legend.frameon': False, 'legend.handletextpad': .45, 'legend.columnspacing': 1.35,
                         'axes.axisbelow': True, 'axes.edgecolor': GRAY, 'xtick.major.size': 2.5,
                         'ytick.major.size': 2.5, 'grid.color': '#dce2e6', 'grid.linewidth': .48,
                         'axes.labelpad': 3, 'savefig.pad_inches': .04, 'mathtext.fontset': 'stix'})


def save(figure, name, folder):
    folder.mkdir(parents=True, exist_ok=True)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for legend in figure.legends:
        for axis in figure.axes:
            assert not legend.get_window_extent(renderer).overlaps(axis.get_window_extent(renderer)), name
    for suffix in ('pdf', 'svg', 'png'):
        figure.savefig(folder / f'{name}.{suffix}', dpi=300, facecolor='white', bbox_inches='tight')
    plt.close(figure)


def hourly_figure(network, folder):
    records = pd.read_csv(network.parent / 'evidence' / 'hourly_headroom.csv')
    failures = pd.read_csv(network.parent / 'evidence' / 'hourly_headroom_failures.csv')
    records = records.query("basis == 'scheduled' and sample == 'all'")
    groups = [records.loc[records.case.eq(name)].set_index('scale') for name in ('full', 'full_err050')]
    histories = failures.pivot(index='scale', columns='signal', values='fraction')
    histories.index = histories.index / 100
    groups.append(histories)
    figure, axes = plt.subplots(1, 3, figsize=(7.24, 2.63), sharey=True, gridspec_kw={'width_ratios': [1.15, 1.1, .85]})
    figure.subplots_adjust(left=.085, bottom=.235, top=.815, right=.99, wspace=.15)
    titles = ['(a) Published forecasts', '(b) Errors halved', '(c) Persistent outages']
    for axis, group, title in zip(axes, groups, titles, strict=True):
        for name, label, color, marker, line in [('error', 'Forecast error', GREEN, 'o', '-'),
                                                  ('unanticipated', 'Unanticipated ramp', BLUE, 's', '--'),
                                                  ('observed', 'Observed ramp', RED, '^', '-.'),
                                                  ('outage_rates', 'Expected capacity deficit', '#583f80', 'D', ':')]:
            if name in group:
                axis.plot(group.index, group[name], label=label, marker=marker, color=color, markersize=3.9,
                          markeredgewidth=.6, markeredgecolor='white', lw=1.15, ls=line)
        axis.set_title(title)
        axis.set_xlabel('Headroom multiplier, $k$')
        axis.grid(axis='y')
        axis.set_ylim(-5, 106)
        axis.set_yticks(range(0, 101, 20))
    axes[0].set_xticks([0, .5, 1., 1.5, 2.])
    axes[1].set_xticks([0, .3, .6, .9, 1.2])
    axes[2].set_xticks(histories.index)
    axes[0].set_ylabel('ENS on selected days (%)')
    figure.legend(*axes[2].get_legend_handles_labels(), loc='upper center', ncol=4, bbox_to_anchor=(.52, 1.07))
    save(figure, 'fig_hourly_headroom', folder)


def coverage_figure(network, folder):
    summary = pd.read_csv(network / 'reserve_level_summary.csv', index_col=0)
    policies = [policy for policy in LEVELS + ['error_oracle'] if policy in summary.index]
    summary = summary.loc[policies]
    parts = summary[['mechanism_capacity_mwh', 'mechanism_ramp_mwh', 'mechanism_lines_mwh']].clip(lower=0)
    np.testing.assert_allclose(parts.sum(axis=1), summary.unserved_mwh, atol=1e-5)
    fractions = parts.div(parts.sum(axis=1), axis=0) * 100
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.95), sharey=True, gridspec_kw={'width_ratios': [1.05, 1.4]})
    figure.subplots_adjust(left=.105, right=.985, bottom=.17, top=.84, wspace=.13)
    positions = np.arange(len(policies))
    labels = ['$T_d=\\Delta_d$' if name == 'error_oracle' else f'{int(name[-3:]) / 100:.1f}' for name in policies]
    axis = axes[0]
    axis.set(yticks=positions, yticklabels=labels, ylim=(len(policies) - .4, -.6))
    axis.set_xscale('log')
    axis.set_xlim(.17, 1200)
    axis.set_xticks([.2, 1, 10, 100, 1000], ['0.2', '1', '10', '100', '1,000'])
    axis.tick_params(which='minor', bottom=False)
    axis.grid(axis='x')
    axis.set_title('(a) Daily mean ENS')
    axis.set_xlabel('ENS (MWh/day, log scale)')
    for index, value in enumerate(summary.unserved_mwh):
        axis.hlines(index, .17, value, color='#aac4d8', lw=1.4)
        axis.plot(value, index, color=BLUE, marker='o', ms=4)
        axis.annotate(f'{value:.2f}', xy=(value, index), xytext=(-5 if value > 200 else 5, 0),
                      textcoords='offset points', va='center', ha='right' if value > 200 else 'left',
                      fontsize=7.6, bbox={'facecolor': 'white', 'pad': .15, 'edgecolor': 'none'})
    axis = axes[1]
    left = np.zeros(len(policies))
    for name, label, color in zip(parts, ['Committed capacity', 'Unit ramp limits', 'Transmission limits'],
                                   [BLUE, '#78b9bb', '#e59449'], strict=True):
        axis.barh(positions, fractions[name], left=left, color=color, height=.68, label=label)
        left += fractions[name].to_numpy()
    axis.set_xlim(0, 100)
    axis.tick_params(left=False)
    axis.spines['left'].set_visible(False)
    axis.set_title('(b) Contribution of each constraint')
    axis.set_xlabel('Share of ENS (%)')
    for axis in axes:
        axis.axhline(len(policies) - 1.5, color=GRAY, linewidth=.5, linestyle=':')
    figure.legend(*axes[1].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.54, 1.065), ncol=3)
    save(figure, 'fig_service_coverage', folder)


def decision_figure(network, folder, block):
    table = pd.read_csv(network / 'reserve_level_decisions.csv', index_col=0)
    if tuple(table.index) != VOLL_GRID:
        raise ValueError('Recompute the policy decisions using the shared VOLL grid.')
    shares = pd.DataFrame([json.loads(value) for value in table[f'choice_shares_{block}d']], index=table.index)
    shares = shares.fillna(0).T.sort_index() * 100
    np.testing.assert_allclose(shares.sum(), 100.)
    figure, axis = plt.subplots(figsize=(3.47, 2.42), layout='constrained')
    palette = LinearSegmentedColormap.from_list('shares', ['#f6f9fb', '#87becb', '#10486f'])
    axis.imshow(shares, cmap=palette, vmin=0, vmax=100, aspect='auto', interpolation='none')
    axis.set_xticks(range(len(table)), [f'{value / 1000:g}' for value in table.index])
    axis.set_yticks(range(len(shares)), [f'{int(name[-3:]) / 100:.1f}' for name in shares.index])
    axis.set_xlabel('Value of lost load (thousand $/MWh)')
    axis.set_ylabel('Headroom multiplier, $k$')
    for row, column in np.ndindex(shares.shape):
        value = shares.iloc[row, column]
        if value > 0:
            label = Decimal(str(round(value, 4))).quantize(Decimal('.1'), rounding=ROUND_HALF_UP)
            axis.text(column, row, str(label), va='center', ha='center', color='white' if value >= 67 else '#132b40',
                      fontsize=7.8, weight='bold' if shares.index[row] == table.best_level.iloc[column] else 'normal')
    axis.set_xticks(np.arange(.5, len(table), 1), minor=True)
    axis.set_yticks(np.arange(.5, len(shares), 1), minor=True)
    axis.grid(which='minor', color='white', linewidth=1.)
    axis.tick_params(which='both', length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    save(figure, 'fig_headroom_decision', folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--block', type=int, default=30)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    network = RESULTS / 'highs' / 'reserve_level' / ('smoke' if args.smoke else 'full')
    folder = args.output or (RESULTS / 'figures' / 'smoke' if args.smoke else FIGURES)
    style()
    if not args.smoke:
        hourly_figure(network, folder)
    coverage_figure(network, folder)
    decision_figure(network, folder, args.block)


if __name__ == '__main__':
    main()
