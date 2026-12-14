"""Compare retained shortfall energy with the energy implied by the production limits."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_reliability_evidence import OUT
from plot_rts_reserve_level import BLUE, FIGURES, GRAY, GREEN, RED, save, style


def main():
    style()
    records = pd.read_csv(OUT / 'transition_validation.csv').query('case == "full"').set_index('policy')
    outage = pd.read_csv(OUT / 'outage_approximation.csv')
    figure, axes = plt.subplots(1, 2, figsize=(7.02, 2.65))
    colors = [GRAY, GREEN, BLUE]
    for axis, label, names, upper in zip(axes, ['(a) Intact fleet', '(b) Persistent outages'],
                                           [('rating', 'both'), ('unit', 'transition_expected')], [46, 155]):
        series = []
        for scale in (100, 140, 170):
            if axis is axes[0]:
                values = records.loc[f'rolling_x{scale}', [*names, 'ens']].to_numpy(float) / 276
            else:
                lookup = outage.loc[outage.scale.eq(scale)].set_index('method')
                values = [*lookup.loc[list(names), 'estimated'], lookup.observed.iloc[0]]
            series.append(values)
        for offset, heights, color, legend in zip([-.295, 0., .295], np.asarray(series).T, colors,
                                                ['Rated capacity', 'With start and stop limits', 'Full dispatch']):
            bars = axis.bar(np.arange(3) + offset, heights, width=.235, color=color, label=legend)
            axis.bar_label(bars, labels=[f'{number:.2f}' if number < 10 else f'{number:.0f}' if number > 100 else f'{number:.1f}' for number in heights],
                           fontsize=7.4, padding=1.4)
        axis.set_title(label, loc='left')
        axis.set_ylim(0, upper)
        axis.set_xlim(-.55, 2.55)
        axis.set_xticks(range(3), ['1.0', '1.4', '1.7'])
        axis.set_xlabel('Headroom multiplier')
        axis.grid(axis='y', color='#dee4e8', linewidth=.45)
    axes[0].set_ylabel('Mean daily deficit (MWh)')
    figure.subplots_adjust(bottom=.32, top=.89, left=.085, right=.995, wspace=.20)
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc='lower center', bbox_to_anchor=(.52, -.01))
    save(figure, 'fig_transition', FIGURES)


if __name__ == '__main__':
    main()
