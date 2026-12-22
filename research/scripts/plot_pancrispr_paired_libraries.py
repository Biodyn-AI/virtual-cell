"""Plot the within-cell comparison and technical-library sensitivity from the locked audit."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def draw(source,stem):
    z=json.loads(source.read_text());libs=z['libraries'];names=z['methods'];values=np.array(z['per_patient_mae']);a=values[names.index('control_fitted')]-values[names.index('project__both_shifts')]
    new=np.array(z['outside_previous_cohorts']);r=z['analyses']['mae']['all'];colors={False:'#657D97',True:'#A14E24'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(1,2,figsize=(8.1,3.8),gridspec_kw={'width_ratios':[1.25,1]},layout='constrained')
    first,second=ax
    for i,held in enumerate(new):
        first.plot([0,1],1000*a[:,i],color=colors[bool(held)],alpha=.85 if held else .5,lw=1.5 if held else .9,marker='o',ms=2.8)
    first.axhline(0,color='#252D32',lw=.8,ls='--');first.set_xticks([0,1],['Avana','Humagne-CD']);first.set_xlim(-.12,1.12)
    first.set_ylabel('Learned minus fixed MAE (×10⁻³)');first.set_title('A   Same cell line, two screens',loc='left',fontweight='bold',fontsize=11)
    first.legend(handles=[Line2D([0],[0],color=colors[False],marker='o',ms=4,label='Earlier calibration patients (23)'),Line2D([0],[0],color=colors[True],marker='o',ms=4,label='Outside earlier evaluations (4)')],frameon=False,loc='lower left',fontsize=7.6)
    effect=1000*(a[0]-a[1]);order=np.argsort(effect);second.scatter(effect[order],np.arange(len(order)),c=[colors[bool(new[i])] for i in order],s=17)
    mean=1000*r['interaction']['mean'];lo,hi=1000*np.array(r['interaction']['ci95']);y=len(order)+1.2
    second.errorbar(mean,y,xerr=np.array([[mean-lo],[hi-mean]]),fmt='D',ms=4.5,c='#171C20',capsize=3)
    second.axvline(0,color='#252D32',lw=.8,ls='--');second.set_ylim(-1.5,y+2.5);second.set_yticks([0,13,26,y],['1','14','27','Mean']);second.set_ylabel('Patients, ordered by difference');second.set_xlabel('Avana minus Humagne-CD gap (×10⁻³)');second.set_xlim(-.25,max(effect)*1.1);second.set_title('B   Paired model interaction',loc='left',fontweight='bold',fontsize=11)
    fig.savefig(stem.with_suffix('.pdf'));fig.savefig(stem.with_suffix('.png'),dpi=200);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scores',type=Path);p.add_argument('output_stem',type=Path);args=p.parse_args();draw(args.scores,args.output_stem)
