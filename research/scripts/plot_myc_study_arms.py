"""Plot study-level MYC contrasts and the movement in each normalized assay arm."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def draw(output):
    cohorts = json.loads((ROOT/'results/myc_assay_contexts.json').read_bytes())
    arms = json.loads((ROOT/'results/myc_cross_study_platforms.json').read_bytes())['MYC_arms']['EGF']
    blue, red = '#155c82', '#b74428'
    fig,(a,b) = plt.subplots(1,2,figsize=(9.5,3.75),gridspec_kw={'width_ratios':[1.6,1]})
    for ax in (a,b):
        ax.axhline(1,color='#72777a',lw=1,ls='--',zorder=0)
        ax.spines[['top','right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e4e7e7',lw=.7)
    hours = ['1','4','8','24','48']
    gross = cohorts['gross_RPPA']['hours']
    a.plot(range(5),[gross[h]['fold_from_arm_medians'] for h in hours],color=blue,lw=1.1,label='Gross · ratio of arm medians')
    for index,h in enumerate(hours):
        a.scatter(index+np.array([-.08,0.,.08]),list(gross[h]['paired_fold'].values()),color=blue,s=19,
                  marker='o',label='Gross · individual RPPA pairs' if index==0 else None)
    early = list(cohorts['mclean_RPPA']['early_1h']['ligand_alone']['paired_fold'].values())
    a.scatter([-.08,0,.08],early,s=33,marker='^',facecolors='none',edgecolors=red,label='McLean · individual RPPA pairs')
    a.scatter([.09,3.1],[arms['TMT']['EGF_over_PBS_1h'],arms['TMT']['EGF_over_PBS_24h']],color=red,marker='D',
              s=32,label='McLean · TMT, one pair per time')
    a.set(xticks=range(5),xticklabels=hours,xlabel='Hours after treatment',ylabel='MYC protein, EGF / PBS',ylim=(.68,1.91))
    a.set_title('MYC response to EGF',loc='left',fontweight='bold')
    a.legend(loc='upper left',fontsize=7.2,framealpha=.95)
    b.bar(np.array([0,1])-.17,[arms['RPPA'][k+'_24_over_1'] for k in ('EGF','PBS')],width=.31,color=blue,label='Gross RPPA')
    b.bar(np.array([0,1])+.17,[arms['TMT'][k+'_24_over_1'] for k in ('EGF','PBS')],width=.31,color=red,label='McLean TMT')
    b.set(xticks=[0,1],xticklabels=['EGF arm','PBS arm'],ylabel='MYC signal, 24 h / 1 h',ylim=(0,1.45))
    b.set_title('Change within each arm',loc='left',fontweight='bold')
    b.legend(loc='upper right',ncol=2,fontsize=7.2,frameon=False)
    fig.tight_layout(pad=1.1)
    fig.savefig(output,dpi=155,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    draw(parser.parse_args().output)
