"""Plot the frozen gene-fitness forecasts and donor-level effects of individualization."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot(study, dest):
    scores=json.loads((study/'anchor_review.json').read_text())
    shared=scores['shared_primary'];wide=scores['project_primary']
    display=[('anchored_433','Frozen dome model'),('anchored_433_075','75% individual variation'),
             ('specialized_anchor_433','Shared-gene model'),('static_433','Same static gene profile'),
             ('affine40_clean_trplet','Calibrated TrPLet refit'),('offset_trplet','Calibrated TrPLet'),
             ('conventional_plus_0.5','2D-specific adjustment'),('raw_trplet','Original TrPLet')]
    colors=['#006c66','#819090','#396a8f','#657379','#9b513e','#9b513e','#657379','#9b513e']
    fig,(left,right)=plt.subplots(1,2,figsize=(11.2,4.7),gridspec_kw={'width_ratios':[1.55,1]})
    for i,((key,_),color) in enumerate(zip(display,colors)):
        value=shared['methods'][key]['mae']
        left.scatter(value,i,s=49,color=color,zorder=3)
        left.text(value+.0007,i,f'{value:.4f}',ha='left',va='center',color=color,fontsize=8)
    left.set(yticks=range(len(display)),yticklabels=[label for _,label in display],ylim=(len(display)-.4,-.7),
             xlim=(.172,.215),xlabel='Mean absolute error on 5,328 genes')
    left.set_title('Forecast error in new donors',loc='left',fontweight='bold',fontsize=12)
    gains=np.array(wide['per_donor_gain_over_static'])
    order=np.argsort(gains)
    right.axvline(0,color='#687378',linewidth=1,zorder=1)
    for i,g in enumerate(gains[order]):
        c='#006c66' if g>0 else '#ae553b'
        right.plot([0,g],[i,i],linewidth=2,color=c)
        right.scatter(g,i,s=28,color=c)
    right.set(yticks=[],xlabel='Reduction in error on 15,025 genes',ylim=(-1,len(order)),xlim=(-.0014,.0020))
    right.xaxis.set_major_locator(plt.MaxNLocator(4))
    right.set_title('Benefit of an individual forecast',loc='left',fontweight='bold',fontsize=12)
    for ax in (left,right):
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.14);ax.tick_params(axis='y',length=0)
    fig.subplots_adjust(left=.196,right=.98,bottom=.18,top=.75,wspace=.31)
    fig.suptitle('Testing organoid fitness forecasts after a change of culture',x=.025,y=.96,ha='left',fontweight='bold',fontsize=17)
    fig.text(.025,.85,'12 new donors  •  Each line at right is one donor, relative to the same static assay reference.',fontsize=10,color='#49545b')
    for ext in ('pdf','png'):fig.savefig(dest/('organoid_adherent_transfer.'+ext),dpi=160,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args();plot(a.study,a.dest)
