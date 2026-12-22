"""Plot selected frozen laboratory comparisons from public project result packets."""
import gzip,json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

repo=Path(sys.argv[1]);out=repo/'results'
def record(name):
    p=out/name
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
panels=[]
def row(task,site,estimate,competitor,source):
    panels.append(dict(task=task,site=site,estimate=estimate,competitor=competitor,
                       excess_error=(estimate/competitor)-1,source=source))
file='repeat_six_hour_mature_rna_scores.json.gz';d=record(file)['full_scores']
for site in ('Boston','Utrecht'):
    x=d['panels']['site_measured/'+site];row('RNA retention · 6 h',site,x['mae'][d['nominee']],x['mae'][x['best']],file)
file='repeat_dallas_munich_eight_hour_scores.json.gz';d=record(file)
for site in ('Munich','Dallas'):
    x=d['panels']['linux/0/2/primary/'+site+'/pooled'];row('Converted reads · 8 h',site,x['mae'][d['nominee']],x['mae'][x['best'][0]],file)
file='repeat_turnover_16h_atlas115_summary.json';d=record(file)
for site in ('Boston','Colorado'):
    x=d['primary'][site.lower()];row('Protein retention · 16 h',site,x['score'][x['nominee']]['mae'],x['score'][x['strongest']]['mae'],file)
file='repeat_p21_cdk2_rank122_summary.json';d=record(file)
for s,site in [('boulder_primary','Boulder'),('london_WT','London')]:
    x=d['primary'][s];b=x['field'][x['strongest']]['mae'];row('p21 from CDK2',site,b-x['gain'],b,file)
file='repeat_nci_chronological_peer_scores.json.gz';d=record(file)
for s,site in [('FF','SRI'),('FG','Pittsburgh')]:
    x=d['site_scores'][s]['all'];row('Drug growth response',site,x['methods'][d['nominee']]['mae'],x['methods'][x['strongest']['best'][0]]['mae'],file)
file='repeat_channels_scores.json';d=record(file)
for site in ('Stuttgart','Bordeaux'):
    x=d[site];row('Metabolic isotope profile',site,x['mean_tv']['pathway_transfer'],x['mean_tv'][x['best']],file)
file='repeat_converted_rna_probability_scores.json';d=record(file)
for panel,title in [('primary','RNA interval · primary'),('deep','RNA interval · high coverage')]:
    for site in ('Munich','Dallas'):
        x=d['panels'][f'{panel}/site_measured/{site}'];n=d['nominee'];q=x['methods']
        row(title,site,q[n]['pinball'],min(v['pinball'] for k,v in q.items() if k!=n),file)
(out/'repeat_cross_task_snapshot.json').write_text(json.dumps(panels,indent=2)+'\n')
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
fig,ax=plt.subplots(figsize=(9.5,7.6));fig.subplots_adjust(left=.43,right=.92,top=.88,bottom=.19)
positions=np.array([i+.48*(i//2) for i in range(len(panels))]);v=np.array([p['excess_error'] for p in panels])
ax.axvline(0,color='#273d52',lw=1.1,zorder=1)
for i,(y,gain,d) in enumerate(zip(positions,v,panels)):
    color='#126661' if gain<0 else '#496581';ax.plot([0,gain],[y,y],color=color,lw=2.2);ax.scatter(gain,y,s=28,color=color,zorder=2)
    ax.annotate(f'{gain:+.1%}',(gain,y),xytext=(5,0),textcoords='offset points',va='center',fontsize=8,color='#233447')
    ax.text(-.02,y,d['site'],ha='right',va='center',transform=ax.get_yaxis_transform(),fontsize=9)
    if i%2==0:
        ax.text(-.76,y+.5,d['task'],ha='left',va='center',transform=ax.get_yaxis_transform(),fontsize=9.6,fontweight='bold',color='#233447')
        if i:ax.axhline(y-.75,linewidth=.55,color='#dcdfdf',zorder=0)
ax.set_yticks([]);ax.set_ylim(positions[-1]+.65,-.7);ax.set_xlim(-.045,max(v)*1.15)
ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Relative excess error over the strongest tested alternative',labelpad=9)
ax.grid(axis='x',color='#dee3e7',linewidth=.5);ax.set_axisbelow(True);ax.spines['bottom'].set_color('#aab7bf')
fig.text(.1,.94,'Frozen predictions across human-cell assays',weight='bold',fontsize=18,color='#1d3043')
fig.text(.1,.902,'Point estimates within each task. Zero marks the best alternative. Lower is better.',fontsize=10,color='#3a4b59')
fig.text(.1,.040,'Each pair uses its own loss and comparator field. The high-coverage RNA interval rows are a registered subset\nof the primary genes. Confidence intervals and sample sizes are reported in the linked studies.',fontsize=8.5,color='#485a66')
fig.savefig(out/'figures/repeat_cross_task_snapshot.png',dpi=180,facecolor='white');plt.close(fig)
