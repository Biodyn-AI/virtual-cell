"""Plot the external tissue contrasts and individual-gene rankings from the sealed study."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from organoid_tissue_response_score import checked


def draw(folder,source,seal,out):
    with checked(folder,'tissue',seal) as f:
        keep=f['eligible'];genes=f['genes'][keep]
        bank=f['mean'][f['methods'].tolist().index('november_transport')]
    tab=pd.read_csv(source/'next_gen_dependency_lineage_tests.csv')
    tab['gene']=tab.Dependency.str.replace(r' \([0-9]+\)$','',regex=True)
    by=tab.pivot(index='gene',columns='OncotreeLineage',values='Ingroup Mean').reindex(genes)
    y=(by.Pancreas-by.Breast).to_numpy();x=bank[1,keep]-bank[0,keep]
    active=np.isfinite(y)
    z=json.loads((folder/'tissue_and_marker_scores.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10.1,4.7),gridspec_kw={'width_ratios':[1.03,1.]})
    fig.subplots_adjust(left=.095,right=.98,bottom=.25,top=.81,wspace=.50)
    ax=axes[0]
    ax.scatter(x[active],y[active],s=7,color='#256976',alpha=.26,edgecolors='none',rasterized=True)
    lower=min(x[active].min(),y[active].min());upper=max(x[active].max(),y[active].max())
    ax.plot([lower,upper],[lower,upper],color='#647582',linewidth=.75,linestyle='--',zorder=0)
    ax.axhline(0,color='#c4ccd0',linewidth=.6,zorder=0);ax.axvline(0,color='#c4ccd0',linewidth=.6,zorder=0)
    ax.set_xlabel('Predicted difference in fitness');ax.set_ylabel('Observed difference in fitness')
    ax.set_title('Pancreas minus breast',loc='left',pad=14,fontweight='bold',fontsize=12)
    ax.text(.03,.97,'4,787 genes\n14 breast and 23 pancreatic organoids',va='top',transform=ax.transAxes,fontsize=8)
    panel=z['individuals']['all']
    methods=[('november_transport','November transfer','#989fa4','o'),('centered_patient_mix','Patient model','#006476','s'),
             ('marker_elastic_128_0.05','Elastic net','#ba592e','^')]
    ax=axes[1];ranks=np.arange(len(panel['genes']))
    for i,(name,label,color,symbol) in enumerate(methods):
        v=[g['spearman'] for g in panel['methods'][name]['per_gene']]
        ax.scatter(v,ranks+(i-1)*.19,s=23,marker=symbol,color=color,label=label,zorder=3)
    ax.set_yticks(ranks,labels=panel['genes']);ax.invert_yaxis()
    ax.axvline(0,color='#9da6ac',linewidth=.9);ax.grid(axis='y',color='#e1e4e6',linewidth=.6)
    ax.set_title('Ranking individual organoids',loc='left',pad=14,fontweight='bold',fontsize=12)
    ax.set_xlabel('Per-gene Spearman correlation');fig.legend(*ax.get_legend_handles_labels(),frameon=False,ncol=3,fontsize=8,loc='lower right',bbox_to_anchor=(.98,.084))
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=8);ax.spines[['left','bottom']].set_color('#71808b')
    fig.suptitle('External tests of gene-knockout fitness',fontsize=16,fontweight='bold',x=.095,ha='left',y=.975)
    fig.text(.095,.035,'Left: mean difference between tissues. Right: nine investigator-selected genes, 84 organoids and 83 analysis units.',fontsize=8,color='#4c5961')
    out.parent.mkdir(exist_ok=True,parents=True)
    for suffix in ['png','pdf']:fig.savefig(out.with_suffix('.'+suffix),dpi=210,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['folder','source','seal','output']:p.add_argument(name,type=Path)
    a=p.parse_args();draw(a.folder,a.source,a.seal,a.output)
