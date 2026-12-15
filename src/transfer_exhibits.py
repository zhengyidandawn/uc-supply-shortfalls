"""Build the transfer tables and figures from matched simulation records."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from plot_rts_reserve_level import BLUE, RED, GREEN, GRAY, FIGURES, save, style
from transfer_inputs import OUT


def table(name, caption, headers, rows):
    result = [r'\begin{table}[pos=!htbp]', r'\centering', r'\caption{'+caption+'}', r'\label{tab:'+name+'}',
              r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l' + 'r'*(len(headers)-1)+'@{}}',
              r'\toprule', ' & '.join(headers)+r'\\',r'\midrule']
    for values in rows:
        if values:
            assert len(values)==len(headers)
            result.append(' & '.join(values)+r'\\')
        else:
            result.append(r'\addlinespace[3pt]')
    return '\n'.join(result+[r'\bottomrule',r'\end{tabular*}',r'\end{table}',''])


def effects():
    rows = []
    for record in pd.read_csv(OUT/'rts_attribution.csv').itertuples():
        np.testing.assert_allclose(record.rated-record.transition,record.startup+record.shutdown)
        np.testing.assert_allclose(record.rated-record.transition,record.kept_gain+record.changed_gain+record.other_gain)
        values = [record.rated,record.start,record.stop,record.transition,record.startup,record.shutdown]
        rows.append([f'{record.scale/100:.1f}',*[f'{value:.2f}' for value in values],str(record.swaps),f'{record.gain_pp:.2f}'])
    return table('endpoints',r'RTS daily ENS errors (MWh) for ratings, startup alone, shutdown alone and both limits. The two gains allocate the reduction in mean absolute error. Replacements count dates entering the list of 28. The last column gives the change in ENS share in percentage points.',
                 ['$k$','Ratings','Start','Stop','Both','Start gain','Stop gain','Replacements','Change'],rows)


def signed(value, digits=2):
    return f'${value:.{digits}f}$'


def selection(data):
    rows = []
    for row in data.query('case!="stress"').itertuples():
        if row.scale==100 and rows:
            rows.append([])
        values = [row.reference,row.mcse,row.error_pct,row.surprise_pct,row.ramp_pct]
        intervals = [f'[{signed(getattr(row, prefix+"_low"),1)}, {signed(getattr(row, prefix+"_high"),1)}]'
                     for prefix in ('error_vs_surprise_block','error_vs_ramp_block')]
        rows.append([('Typical' if row.case=='typical' else 'API')+f' {row.year}',f'{row.scale/100:.1f}',
                     *[f'{value:.2f}' for value in values],*intervals])
    caption = r'Published ratings. Mean daily ENS and Monte Carlo standard error (SE) in MWh over 64 histories. Error, unanticipated ramp ($U$) and observed ramp ($Y$) give shares of ENS (\%) on 37 dates. The final columns give paired 95\% intervals for the advantage of error over each ramp in percentage points.'
    return table('transfer',caption,['Case','$k$','ENS','SE','Error','$U$','$Y$','Error $-U$','Error $-Y$'],rows)


def timing(data, replay):
    serial = pd.read_csv(OUT/'serial.csv')
    assert len(serial)==36 and serial.maximum_difference.max()<1e-5
    times = serial.pivot(index=['case','scale'],columns='method',values='seconds')
    bias = replay.query('year==2017').pivot(index=['case','scale'],columns='method',values='bias_pct')
    rows = []
    for row in data.query('year==2017').itertuples():
        index = row.case,row.scale
        if row.scale==100 and rows:
            rows.append([])
        values = times.loc[index]
        errors = bias.loc[index]
        case = dict(typical='Typical', api='API',stress='Stress')[row.case]
        rows.append([case,f'{row.scale/100:.1f}',f'{row.reference:.2f}',f'{values.network:.2f}',
                     f'{values.area:.3f}',f'{values.fixed:.2f}',f'{values.adaptive:.2f}',
                     *[signed(errors[method],3) for method in ('area','fixed','adaptive')]])
    return table('replay-time', r'Independent replay in 2017. ENS is full-network mean daily loss (MWh). Times (s) cover 64 histories for full dispatch, a single area, a fixed list and lists by history. The final three columns give signed annual ENS errors (\%) relative to full dispatch, averaged in energy before division.',
                 ['Case','$k$','ENS','Full','Area','Fixed','By history','Area','Fixed','By history'],rows)


def ablation(data, replay):
    rows = []
    for item in data.query('case=="stress"').itertuples():
        if rows and item.scale==100:
            rows.append([])
        sample = replay[(replay.year==item.year)&(replay.scale==item.scale)&(replay.case=='stress')].set_index('method')
        rows.append([str(item.year),f'{item.scale/100:.1f}',f'{item.reference:.2f}',f'{item.mcse:.2f}',
                     f'{item.adaptive_captured:.2f}',*[f'{abs(sample.at[method,"bias_pct"]):.2f}' for method in
                     ('transition','repair','network','fixed','adaptive')]])
    return table('replay-stress',r'Half ratings. Full mean daily ENS and its Monte Carlo standard error (SE) in MWh. Share gives the percentage of ENS on dates selected per history. The last five columns give absolute percentage errors in mean annual ENS with successively more information and with two alternative replay lists.',
                 ['Year','$k$','ENS','SE','Share','Run limits','Repair','Network','Fixed','By history'],rows)


def exhibits(verify=False):
    data = pd.read_csv(OUT/'comparisons.csv')
    replay = pd.read_csv(OUT/'replay.csv')
    assert len(data)==27 and len(replay)==270
    assert data.max_gap.max()<=.01 and data.adaptive_max.max()<1e-5 and data.fixed_max.max()<1e-5
    assert data.adaptive_path_missed.sum()==0 and data.adaptive_path_count.sum()==6912
    for name,content in [('transfer_table',timing(data,replay)),('endpoint_table',effects()),
                         ('transfer_selection',selection(data)),('transfer_ablation',ablation(data,replay))]:
        path = FIGURES.parent/(name+'.tex')
        if verify:
            assert path.read_text(encoding='utf8')==content, path
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(content,encoding='utf8')
    print('Checked 27 cases, 270 replay estimates and four transfer tables.')


def figure():
    import matplotlib.pyplot as plt
    style()
    data = pd.read_csv(OUT/'comparisons.csv').query('case=="stress"').sort_values(['year','scale'])
    fig, axes = plt.subplots(1,2,figsize=(7.02,2.95))
    positions = np.array([0,1,2,3.6,4.6,5.6,7.2,8.2,9.2])
    for panel,measure,title,label,limits in zip(axes,('mae','pct'),('(a) Daily loss estimates','(b) Selection of 37 dates'),
                   ('Mean absolute error (MWh)','Share of ENS (%)'),((0,185),(10,36))):
        for name,method,color,marker in [('transition','Aggregate capacity',GRAY,'o'),('line','Single line',RED,'s'),('network','Joint constraints',BLUE,'^')]:
            for group in range(3):
                subset = slice(3*group,3*group+3)
                panel.plot(positions[subset],data[name+'_'+measure].to_numpy()[subset],color=color,marker=marker,
                           markersize=4.4,linewidth=1.25,markeredgewidth=.6,markeredgecolor='white',label=method if group==0 else None)
        for tick,year in zip([1,4.6,8.2],['2017','2018','2019']):
            panel.text(tick,-.157,year,transform=panel.get_xaxis_transform(),ha='center',va='top',fontsize=8.1)
        for boundary in (2.8,6.4):
            panel.axvline(boundary,color='#acbbc6',lw=.75,ls=':')
        panel.set_title(title)
        panel.set_ylabel(label)
        panel.set_ylim(*limits)
        panel.set_xlim(-.44,9.64)
        panel.set_xticks(positions,['1.0','1.4','1.7']*3)
        panel.grid(axis='y')
    fig.subplots_adjust(bottom=.24,top=.81,wspace=.3)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.055),ncol=3)
    save(fig,'fig_network_transfer',FIGURES)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    exhibits(args.verify)
    if not args.verify:
        figure()
