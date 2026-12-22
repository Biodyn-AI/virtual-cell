"""Plot frozen historical gene classifications alongside the independent Carrera RNA errors."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

RESULTS = Path(__file__).resolve().parents[1]/'results'


def plot(output):
    with gzip.open(RESULTS/'rna_early_reliability_freeze.json.gz') as stream:
        prior = json.load(stream)
    with gzip.open(RESULTS/'flat90_gupta_stock_score.json.gz') as stream:
        independent = json.load(stream)['genes']
    with gzip.open(RESULTS/'flat90_nuclear_proxy_parent.json.gz') as stream:
        forecasts = json.load(stream)['genes']
    miss = json.loads((RESULTS/'flat90_gupta_stock_freeze.json').read_bytes())['repeat_misses']
    categories = [(prior['selected'],'Passed the historical reliability rule'),(miss,'Persistent early RNA errors')]
    figure,axes=plt.subplots(1,2,figsize=(11.5,7.8),gridspec_kw={'wspace':.28})
    cmap=LinearSegmentedColormap.from_list('transfer',['#a54e37','#e6b49f','#fbfaf5','#a4cece','#12676b'])
    cmap.set_bad('#e2e5e5')
    for axis,(roster,title) in zip(axes,categories):
        values=[]
        for gene in roster:
            old=prior['genes'][gene]['measurements']
            row=[old[c]['improvement'] if c in old else np.nan for c in prior['early_studies']]
            record=independent[gene]
            if record['eligible']:
                observed=np.array(record['observed']['guide_balanced'][1:])
                predicted=np.log2(forecasts[gene]['mature_fold'][1:])
                row.append(np.mean(np.abs(observed)-np.abs(observed-predicted)))
            else:
                row.append(np.nan)
            values.append(row)
        colors=axis.imshow(values,aspect='auto',interpolation='nearest',vmin=-.15,vmax=.15,cmap=cmap)
        axis.set_ylim(20.5,-.5)
        axis.set_yticks(range(len(roster)),roster,fontsize=9)
        axis.set_xticks(range(6),['Kiselev','Lauriola','Wolfer','Bossel','Nuclear\n30 min','Carrera'],rotation=25,ha='left',fontsize=9)
        axis.xaxis.tick_top()
        axis.tick_params(length=0)
        axis.set_title(title,loc='left',fontsize=11,pad=44)
        axis.vlines(4.5,-.5,len(roster)-.5,color='#263b40',lw=1.8)
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.suptitle('Early RNA prediction accuracy across MCF10A studies',fontsize=17,x=.08,ha='left',y=.98)
    figure.subplots_adjust(left=.12,right=.97,bottom=.15,top=.81)
    bar=figure.colorbar(colors,cax=figure.add_axes([.34,.07,.38,.019]),orientation='horizontal',extend='both')
    bar.set_label('Reduction in mean absolute log₂ error versus no change',size=10)
    bar.ax.tick_params(labelsize=9)
    figure.text(.12,.112,'Teal marks lower error. Gray marks an unavailable measurement. Carrera was scored after the groups were frozen.',fontsize=9)
    figure.savefig(output,dpi=165,bbox_inches='tight',facecolor='white')
    plt.close(figure)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    plot(p.parse_args().output)
