"""Draw the external benchmark directly from archived donor errors and family definitions."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from organoid_weke_score import paired


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def family_gains(report, budget):
    comparison = report['comparisons'][budget]
    method = comparison['candidate']
    methods = report['methods']
    eligible = comparison['ranking']
    candidate = np.array(methods[method]['by_donor'])
    groups = {
        'Historical median':[n for n in eligible if n=='median'],
        'Published forests':[n for n in eligible if n.startswith('goloco_')],
        'Retrained forests':[n for n in eligible if n.startswith('refit_published_RF')],
        'All alternatives':[n for n in eligible if n!=method],
    }
    sizes = len(candidate)
    draws = np.random.default_rng(81572).integers(0,sizes,(10000,sizes))
    output = {}
    for family, members in groups.items():
        losses = np.array([methods[n]['by_donor'] for n in members])
        best = members[int(losses.mean(1).argmin())]
        output[family] = dict(best=best,rival_mae=float(losses.mean(1).min()),
                              project_mae=float(candidate.mean()), **paired(candidate,losses,draws))
    return output


def draw(results):
    plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.titlelocation':'left','pdf.fonttype':42})
    fig,axes = plt.subplots(3,2,figsize=(9.2,8.0))
    fig.subplots_adjust(left=.19,right=.97,bottom=.10,top=.83,wspace=.75,hspace=.68)
    families = ['Historical median','Published forests','Retrained forests','All alternatives']
    for col,name in enumerate(['landmark','second']):
        report = read(results/('pancrispr_'+name+'_scores.json.gz'))
        for row,budget in enumerate(['historical','matched_library','control_trained']):
            ax = axes[row,col]
            metrics = family_gains(report,budget)
            ax.axvline(0,color='#485663',ls='--',lw=.8,zorder=1)
            for i,family in enumerate(families):
                item = metrics[family]; val = item['gain']; lo,hi = item['ci95']
                color = '#146961' if family=='All alternatives' else '#38556d'
                # Draw each interval directly so asymmetric competitor reselection remains valid.
                ax.plot([lo,hi],[i,i],color=color,lw=1.6,zorder=2)
                ax.scatter(val,i,color=color,s=28,zorder=3)
            ax.set(yticks=range(4),yticklabels=families,ylim=(3.55,-.55))
            ax.grid(axis='y',color='#e5e9e9',lw=.65)
            ax.tick_params(axis='y',length=0,pad=6)
            ax.tick_params(axis='x',length=3,color='#849097')
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.ticklabel_format(axis='x',style='plain',useOffset=False)
            label = ['Historical profiles','Fixed library correction','Control-trained correction'][row]
            letter = 'ABCDEF'[row*2+col]
            ax.set_title(f'{letter}   {label}',fontsize=9.5,fontweight='bold',pad=8)
        fig.text([.19,.64][col],.96,f'{len(report["patients"])} held patients',fontsize=15,weight='bold',color='#243846')
        fig.text([.19,.64][col],.915,'New to the catalog' if col==0 else 'Previously catalogued, unscreened',fontsize=9,color='#47535a')
    fig.text(.53,.025,'Mean absolute error of comparator minus model  ·  positive values favor the model',ha='center',fontsize=10)
    path=results/'figures'/'pancrispr_landmark_replication'
    path.parent.mkdir(exist_ok=True)
    for extension in ['png','pdf']:
        fig.savefig(path.with_suffix('.'+extension),dpi=220,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    draw(parser.parse_args().results)
