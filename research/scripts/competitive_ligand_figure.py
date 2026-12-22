"""Plot the registered HeLa forecasts and the independent, site-resolved ERK trajectories."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def normalized(x):
    x=np.asarray(x,dtype=float)
    effect=x-x[..., :1]
    return effect/np.max(abs(effect),axis=-1,keepdims=True)


def render(directory, path):
    def load(name):
        with gzip.open(directory/name) as stream:return json.load(stream)
    frozen=load('competitive_ligand_hela_forecasts.json.gz')
    scored=load('competitive_ligand_hela_scores.json.gz')
    time=frozen['times']
    fig,axes=plt.subplots(1,3,figsize=(10.8,3.9),sharey=True)
    labels={'antibody':'Dual-pERK immunoblot','ERK1':'ERK1 activation-loop peptide','ERK2':'ERK2 activation-loop peptide'}
    for ax,(name,label) in zip(axes,labels.items()):
        reps=np.asarray(scored[name]['TGF_replicates'])
        for trace in normalized(reps):
            ax.plot(time,trace,color='#b9b9b9',lw=1,alpha=.72,zorder=1)
        ax.plot(time,normalized(reps.mean(axis=0)),'o-',color='#1e2731',lw=2.2,ms=4.4,label='Measured TGF-α')
        forecasts=frozen['assays'][name]['forecasts']
        for k,c,style,legend in [('same_stock_EGF','#347eb1','--','HeLa EGF control'),
                                ('EGF_plus_empirical','#ca611e','-.','EGF + breast-cell correction')]:
            ax.plot(time,normalized(forecasts[k]),color=c,ls=style,lw=2.1,label=legend)
        ax.set_title(label,fontsize=11);ax.set_xlabel('Minutes after stimulus')
        ax.set_xticks([0,8,40,90]);ax.set_xlim(-2.5,93);ax.set_ylim(-.04,1.16)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#dedede',lw=.55,zorder=0)
    axes[0].set_ylabel('Change from baseline / peak change')
    fig.suptitle('TGF-α responses in HeLa cells',x=.068,ha='left',fontsize=16,weight='bold')
    handles,entries=axes[0].get_legend_handles_labels()
    fig.legend(handles,entries,ncol=3,loc='lower center',frameon=False,fontsize=9)
    fig.text(.068,.895,'Gray lines show individual replicates. Each forecast used HeLa EGF as its reference.',fontsize=9,color='#48525f')
    fig.subplots_adjust(left=.074,right=.987,top=.77,bottom=.23,wspace=.16)
    fig.savefig(path,dpi=180,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();render(a.directory,a.output)
