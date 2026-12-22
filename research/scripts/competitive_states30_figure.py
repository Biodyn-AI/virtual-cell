"""Plot direct RNA detection errors and paired downstream errors from the November 30 scorecard."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def draw(card, out):
    tasks = {row['id']: row for row in json.loads(card.read_text())['tasks']}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.1), layout='constrained',
                                     gridspec_kw={'width_ratios':[1,1.25]})
    colors = ['#21596e', '#bc6443']
    methods = ['target_specific_thinning','target_specific_ratio','fixed_20','unchanged']
    labels = ['Target-specific retention','Target-specific ratio','Fixed 20% retention','Unchanged']
    for i, (state, label) in enumerate([('cm','Heart (57)'),('npc','Neural progenitor (48)')]):
        row = tasks[f'wtc30_{state}_direct_detection']
        values = {row['model']: row['model_score'], **row['comparators']}
        left.barh(np.arange(4)+(i-.5)*.34, [100*values[m] for m in methods], height=.31,
                  label=label, color=colors[i])
    left.set_yticks(range(4), labels)
    left.invert_yaxis()
    left.set_xlabel('Mean absolute error (percentage points)')
    left.set_title('Detecting the directly targeted RNA', loc='left', fontweight='bold')
    left.legend(frameon=False, fontsize=9, loc='upper right')
    left.spines[['top','right']].set_visible(False)

    r = tasks['feng_median30_mae']['paired_target_bootstrap']['comparisons']
    names = [('receiving_median','Static recipient median'),('mean_blend','Original ensemble'),
             ('tuned_liu','Tuned Liu'),('median_liu','Median-calibrated Liu')]
    for i,(key,label) in enumerate(names):
        center = r[key]['gain']*1e5
        low, high = np.array(r[key]['gain_95_interval'])*1e5
        right.errorbar(center,i,xerr=[[center-low],[high-center]],fmt='o',color=colors[0],capsize=4)
    right.axvline(0,linewidth=1,linestyle='--',color='#666666')
    right.set_yticks(range(len(names)),[l for _,l in names])
    right.set_ylim(len(names)-.5,-.5)
    right.set_xlabel('Error reduction vs comparator (×10⁻⁵ Feng units)')
    right.set_title('Downstream RNA on 288 held interventions',loc='left',fontweight='bold')
    right.spines[['top','right']].set_visible(False)
    fig.savefig(out,dpi=170,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scorecard',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    draw(args.scorecard,args.output)
