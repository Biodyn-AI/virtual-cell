"""Plot measured performance margins for the physical-plus-ridge RNA forecast."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

root = Path(__file__).resolve().parents[1]
record = json.loads(gzip.decompress((root/'results/repeat_vienna_two_clock_scores.json.gz').read_bytes()))
sites = [('Bethesda', record['bethesda_fixed_ridge'])]
for key,label in (('bounded','Vienna · shallow'),('deeper','Vienna · deeper')):
    if key in record['vienna']:
        sites.append((label,record['vienna'][key]['ridge_comparison']))
families = [('all_pretrained','Best pretrained forecast'),('single','Best other single forecast'),('all','Best rival including blends')]
colors = ['#22577a','#127568','#a4572c']

fig, axes = plt.subplots(1,3,figsize=(11.6,3.8),sharey=True)
fig.subplots_adjust(left=.16,right=.98,bottom=.22,top=.75,wspace=.31)
fig.suptitle('Twelve-hour RNA retention from zero- and six-hour read counts',x=.16,y=.96,
             ha='left',fontsize=15,fontweight='semibold')
fig.text(.16,.856,'Advantage of physical model with ridge correction · positive values favor the corrected model',
         ha='left',fontsize=10,color='#344452')
for ax,(family,title) in zip(axes,families):
    for i,(label,site) in enumerate(sites):
        v=site['competition'][family]
        y=len(sites)-i-1
        lo,hi=np.array(v['interval'])*100
        x=v['gain']*100
        # The point can lie outside an interval which reselects competitors in each draw.
        ax.hlines(y,lo,hi,color=colors[i],linewidth=2)
        ax.plot([lo,hi],[y,y],'|',color=colors[i],markersize=7)
        ax.plot(x,y,'o',color=colors[i],markersize=6)
    ax.axvline(0,color='#86919a',linewidth=.9,ls='--',zorder=0)
    ax.set(title=title,ylim=(-.5,len(sites)-.5))
    ax.set_yticks(range(len(sites)),[f'{label}\n{site["genes"]:,} genes' for label,site in reversed(sites)])
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.grid(axis='y',color='#dfe5e7',linewidth=.7)
    ax.tick_params(axis='both',length=0,labelsize=9)
    ax.title.set_fontsize(10)
    for edge in ('top','right','left'):ax.spines[edge].set_visible(False)
    ax.spines['bottom'].set_color('#98a3a6')
lower=min(site['competition'][key]['interval'][0] for _,site in sites for key,_ in families)*100
upper=max(site['competition'][key]['interval'][1] for _,site in sites for key,_ in families)*100
for ax in axes:ax.set_xlim(min(-1.0,lower-.12),max(1.0,upper+.12))
fig.text(.56,.075,'Reduction in mean absolute error (percentage points), with 95% chromosome-resampling intervals',ha='center',fontsize=9)
for ext in ('pdf','png'):
    fig.savefig(root/'results/figures'/('repeat_rna_external_ridge.'+ext),dpi=190,facecolor='white')
plt.close(fig)

