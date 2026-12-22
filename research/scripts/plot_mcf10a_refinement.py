"""Plot measured and predicted fold changes using the compact verified results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT/'results'/f'{name}.json').read_text())


def main():
    plt.rcParams.update({'font.size':9, 'axes.spines.top':False, 'axes.spines.right':False,
                         'svg.fonttype':'none', 'svg.hashsalt':'MCF10A-refinement'})
    fig, axes = plt.subplots(1, 3, figsize=(11.5,3.5), constrained_layout=True)
    dark, blue, gray = '#1b2931','#007897','#9d6141'
    rna = read('gse69822_dusp6_score')
    counts = rna['assays']['counts']
    ax = axes[0]
    for name in ('native_fold','closed_loop_fold'):
        ax.plot(rna['minutes'], counts['scores'][name]['predicted_fold'],
                color=gray if name=='native_fold' else blue, ls='--' if name=='native_fold' else '-',
                label='Original' if name=='native_fold' else 'Revised')
    ax.plot(rna['minutes'], counts['fold'], 'o-', color=dark, ms=4, label='Measured')
    ax.set(title='DUSP6 RNA after EGF', xlabel='Minutes after stimulation', ylabel='Fold over starting RNA',
           ylim=(0,14.5), xticks=[0,60,120,180,240,300])
    ax.legend(frameon=False, loc='upper left', fontsize=8)
    hgf = read('dusp6_hgf_forecast')
    observed = read('dusp6_hgf_observation')
    reg = next(r for r in hgf['forecasts'] if r['HGF_nM']==hgf['primary_HGF_nM'] and r['model']=='feedback')
    ax = axes[1]
    ax.plot(hgf['hours'], reg['pERK_fold'], color=blue, label='Revised')
    ax.plot(observed['rppa_hours'], 2**np.array(observed['pERK_log2_HGF_minus_PBS']), 'o-', color=dark, ms=4, label='Measured')
    ax.set(title='Phospho-ERK after HGF', xlabel='Hours after stimulation', ylabel='Fold over same-time vehicle',
           ylim=(0,4.2), xticks=[1,8,24,48])
    ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    joint = read('dusp6_feedback_with_pkm2')
    nominal = read('dusp6_feedback')
    observed = read('egf_glycolysis_regulation')['observations_and_benchmarks']
    names = ['ATP','F16BP','ThreePG','PEP']
    for index, name in enumerate(names):
        for run in observed[name]['24']['observed_run_folds']:
            ax.plot(index-.17,run,'o',ms=4,color=dark,label='Measured runs' if index==0 and run==observed[name]['24']['observed_run_folds'][0] else None)
        for doc, offset, marker, color, label in [(nominal,0.,'+',gray,'DUSP6 demand'),(joint,.17,'x',blue,'With PKM2 control')]:
            rows = {r['dose_nM']:r['metabolic_states'][0] for r in doc['cases'] if 'metabolic_states' in r}
            col = doc['metabolic_state_names'].index(name)
            ax.plot(index+offset,rows[1.56][col]/rows[0.][col],marker,ms=7,color=color,label=label if index==0 else None)
    ax.set(title='Metabolites at 24 h after EGF', ylabel='Fold over same-time control', xlim=(-.5,3.6),
           xticks=range(4), xticklabels=['ATP','F1,6BP','3PG','PEP'], ylim=(0,7.2))
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    for panel in axes:
        panel.axhline(1, color='#999', lw=.7, ls=':', zorder=0)
    destination = ROOT/'docs/MCF10A_REFINEMENT_RESULTS.svg'
    fig.savefig(destination, metadata={'Date':None})
    destination.write_text('\n'.join(line.rstrip() for line in destination.read_text().splitlines())+'\n')
    plt.close(fig)


if __name__ == '__main__':
    main()
