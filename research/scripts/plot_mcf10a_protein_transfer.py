"""Plot 24-hour RNA, whole-protein and MYC assay contrasts from the scored source files."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT/'results'/name).read_bytes())


def plot(output):
    transfer = read('flat90_whole_protein_transfer.json')
    rna, protein = transfer['RNA_fold_24h'],transfer['hours']['24']
    gross = read('myc_assay_contexts.json')['gross_RPPA']['hours']['24']
    hist = read('myc_histone_observation.json')['hours']['24']['primary']
    growth = read('mcf10a_growth_dilution_audit.json')
    fig,axes = plt.subplots(1,2,figsize=(10.6,4.1),gridspec_kw={'width_ratios':[1,1.16]})
    fig.subplots_adjust(left=.095,right=.985,bottom=.23,top=.82,wspace=.7)
    genes = ['ATR','EIF4EBP1','GRB2']
    for i,(values,label,marker,color) in enumerate([(rna['McLean_training'],'Measured RNA','o','#397965'),
        (rna['predicted']['flat90'],'Modeled RNA','s','#82ae83'),(protein['McLean_TMT']['observed'],'Measured protein','o','#744183'),
        (protein['predictions']['flat90'],'Modeled protein','s','#cd91c4')]):
        axes[0].scatter([values[g] for g in genes],np.arange(3)+(i-1.5)*0.14,marker=marker,color=color,s=32,label=label,zorder=3)
    axes[0].set_yticks(range(3),genes)
    axes[0].set_ylim(2.5,-.55)
    axes[0].set_xlim(.70,4.35)
    axes[0].set_title('RNA and protein in McLean',loc='left')
    axes[0].legend(loc='upper left',bbox_to_anchor=(-.03,-.25),ncol=2,fontsize=8,frameon=False,columnspacing=1.4)
    ax = axes[1]
    points = [list(gross['paired_fold'].values()), [hist['MYC_fold']], [hist['MYC_over_histone_fold']],
              [growth['native_24h_fold']['MYC']], [r['MYC'] for r in growth['adjusted_24h_fold']['2']['net_growth'].values()]]
    labels = ['Gross RPPA (3 cultures)','McLean TMT (1 pair)','TMT / core histones','Model','Model + observed growth']
    for i,values in enumerate(points):
        ax.scatter(values, [i]*len(values), color=('#744183' if i<3 else '#386582'), marker='o' if i<3 else 's', s=31,zorder=3)
    ax.set_xlim(.72,1.78); ax.set_ylim(4.6,-.55)
    ax.set_yticks(range(5),labels,fontsize=9)
    ax.set_title('MYC at 24 hours',loc='left')
    for axis,ticks in zip(axes,([.75,1,1.5,2,3,4],[.75,1,1.25,1.5,1.75])):
        axis.set_xscale('log',base=2)
        axis.set_xticks(ticks,labels=[f'{x:g}' for x in ticks])
        axis.minorticks_off()
        axis.axvline(1,ls='--',lw=1,color='#4a5155')
        axis.grid(axis='x',linewidth=.6,color='#dadfdf')
        axis.set_xlabel('EGF / vehicle fold')
        axis.spines[['top','right','left']].set_visible(False)
        axis.tick_params(axis='y',length=0)
    fig.suptitle('How 24-hour RNA responses carry through to protein in human MCF10A cells',
                 x=.035,ha='left',weight='bold',fontsize=14)
    fig.savefig(output,dpi=155,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    plot(args.output)
