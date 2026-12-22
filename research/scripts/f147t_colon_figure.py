"""Draw the registered cross-laboratory F147T comparison from the saved numerical results."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def draw(scores,output):
    bank=json.loads(scores.read_text())['trplet_shared']['scores']
    methods=[('anchored_433','Released organoid model'),('donor_trained_gene_shrinkage','Gene-wise shrinkage'),
             ('static_dome_conventional','Static organoid + cell-line reference'),('canonical_trplet','Published TrPLet'),
             ('raw_broad_ridge_4.0','Cell-line RNA ridge'),('sanger100_intestine_mean','Intestinal organoid mean')]
    figure,axes=plt.subplots(1,3,figsize=(10.8,3.8),sharey=True,gridspec_kw={'width_ratios':[1.45,1.05,1.1]})
    for ax,condition,metric,title in zip(axes,['WT','WT','difference'],['spearman','top100_overlap','spearman'],
            ['Intact-state rank','Top 100 recovered','KO − intact rank']):
        for i,(name,_) in enumerate(methods):
            row=bank['two_guides_d36_'+condition][name];point=row[metric];color='#006F71' if i==0 else '#495A68'
            if condition=='difference' and row['no_ordering']:
                ax.text(0,i,'constant',fontsize=8,ha='center',va='center',color='#6F7982')
            else:ax.scatter(point,i,c=color,s=51 if i==0 else 34,zorder=3)
        ax.set_title(title,loc='left',fontsize=11,fontweight='bold',pad=10)
        ax.grid(axis='y',color='#E5E9EC',linewidth=.65);ax.tick_params(length=0,labelsize=9)
        for side in ['top','right','left']:ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#A9B2B7')
    axes[0].set_yticks(range(len(methods)),[v for _,v in methods]);axes[0].invert_yaxis()
    axes[0].set_xlim(.38,.45);axes[0].set_xticks([.38,.40,.42,.44]);axes[0].set_xlabel('Spearman correlation',fontsize=9)
    axes[1].set_xlim(0,16);axes[1].set_xticks([0,5,10,15]);axes[1].set_xlabel('Targets out of 100',fontsize=9)
    axes[2].axvline(0,color='#CDD3D7',lw=.8,zorder=0);axes[2].set_xlim(-.025,.025);axes[2].set_xticks([-.02,0,.02]);axes[2].set_xlabel('Spearman correlation',fontsize=9)
    figure.suptitle('Knockout predictions in the independent F147T colon organoid',fontsize=14,x=.015,ha='left',y=.99)
    figure.text(.015,.895,'5,080 shared genes · day 36 versus day 7 · four screen replicates per state · one donor',fontsize=9)
    figure.subplots_adjust(left=.27,right=.985,top=.74,bottom=.15,wspace=.31)
    for ext in ['png','pdf']:figure.savefig(output.with_suffix('.'+ext),dpi=160,bbox_inches='tight')
    plt.close(figure)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('scores',type=Path);a.add_argument('output',type=Path)
    opt=a.parse_args();draw(opt.scores,opt.output)
