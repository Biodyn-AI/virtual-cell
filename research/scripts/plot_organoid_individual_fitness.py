"""Plot individual Broad organoid prediction error and sensitivity to prior model exposure."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(scores,folder):
    panels=json.loads(scores.read_text())['panels']
    unseen_panel=panels['published_unexposed_44']
    previous_panel=panels['previously_measured_40']
    unseen=unseen_panel['methods']
    previous=previous_panel['methods']
    names=['half_centered','centered_patient_mix','broad_ridge_4.0','trplet','trplet_source_clean_refit']
    readable=['Equal blend of deviations','December patient model','Historical RNA ridge','Published TrPLet','TrPLet, overlap removed']
    inks=['#5d6770','#116e67','#5d6770','#994b36','#5d6770']
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    fig,(left,right)=plt.subplots(1,2,figsize=(11.4,4.7),gridspec_kw={'width_ratios':[1.15,1]})
    for j,(k,c) in enumerate(zip(names,inks)):
        a=unseen[k]['mae']
        left.scatter(a,j,s=56,c=c,zorder=3)
        left.text(a+.00019,j,f'{a:.4f}',va='center',color=c,fontsize=9)
    left.set(yticks=np.arange(len(names)),yticklabels=readable,xlim=(min(unseen[k]['mae'] for k in names)-.0007,max(unseen[k]['mae'] for k in names)+.0016),ylim=(4.55,-.55),
             xlabel='Mean absolute error  (lower is better)')
    left.set_title('New organoids',loc='left',fontweight='bold',pad=12)
    left.xaxis.set_major_locator(plt.MaxNLocator(4))
    left.grid(axis='x',alpha=.18);left.tick_params(axis='y',length=0)
    # Only the original published estimator included the previously measured cells.
    compare=['centered_patient_mix','trplet_source_clean_refit','trplet']
    labels=['December patient model','TrPLet, overlap removed','Published TrPLet']
    for i,(k,name) in enumerate(zip(compare,labels)):
        values=[unseen[k]['within_tissue'],previous[k]['within_tissue']]
        right.plot(values,[i-.06,i+.06],color='#9a9f9e',linewidth=2,zorder=1)
        for v,y,marker,col in zip(values,[i-.06,i+.06],['o','s'],['#116e67','#994b36']):
            right.scatter(v,y,s=63,marker=marker,color=col,linewidth=.7,edgecolor='white',zorder=3)
    right.set(yticks=np.arange(3),yticklabels=labels,ylim=(2.65,-.65),xlim=(0,.7),xlabel='Within-tissue correlation  (higher is better)')
    right.set_title('Effect of training-set overlap',loc='left',fontweight='bold',pad=12)
    right.grid(axis='x',alpha=.18);right.tick_params(axis='y',length=0)
    h=[plt.Line2D([],[],marker=m,linestyle='',color=c,label=n) for m,c,n in [('o','#116e67',f"{unseen_panel['analysis_units']} unexposed donors"),('s','#994b36',f"{previous_panel['analysis_units']} previously measured donors")]]
    right.legend(handles=h,frameon=False,loc='lower center',bbox_to_anchor=(.5,-.51),fontsize=8,ncol=1)
    fig.subplots_adjust(left=.205,right=.98,bottom=.30,top=.76,wspace=.75)
    fig.suptitle('Predicting individual gene fitness across 5,328 targets',x=.025,y=.96,ha='left',fontsize=17,fontweight='bold')
    fig.text(.025,.85,'Broad 26Q3 screens  •  Each donor contributes equally. Current registry assigns each historical screen to its donor.',fontsize=10,color='#454e54')
    for ext in ('pdf','png'):fig.savefig(folder/('organoid_individual_fitness_2026_12_05.'+ext),dpi=160,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores',type=Path);parser.add_argument('folder',type=Path)
    args=parser.parse_args();plot(args.scores,args.folder)
