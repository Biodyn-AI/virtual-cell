"""Plot prospective RNA error reductions and scored denominators for each independent study."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from native_rna_coverage import RESULTS, read

STUDIES = [('GSE254479','Köberlin','9 h', '540'), ('GSE24391','Zeisel','20 min–8 h',None),
           ('GSE152409','Gross','24 h','1440'), ('GSE69822','Kiselev','15 min–5 h',None),
           ('GSE53405','Lauriola','20 min–4 h',None), ('GSE6784','Amit','20 min–8 h',None)]
MODELS = [('Sustained · half strength','flat90_shrunk'),('Sustained · full strength','flat90_full'),
          ('Transient + sustained','flat90_transient'),('Upstream attenuation','flat90_erk_attenuated'),('24 h ramp · half strength','training_half_ramp'),
          ('24 h ramp · full strength','training_full_ramp'),('Zeisel curve · half strength','zeisel_half_linear')]


def plot(path):
    stats = []
    for i,(series,_,_,minute) in enumerate(STUDIES):
        summaries = read(RESULTS/('flat90_'+series.lower()+'_score.json.gz'))['summaries']
        cohort = summaries['newly_examined'] if i < 3 else summaries
        stats.append(cohort['complete_curve'] if minute is None else cohort['per_minute'][minute])

    fig,ax = plt.subplots(figsize=(12.2,6.2))
    fig.subplots_adjust(left=.235,right=.985,bottom=.24,top=.71)
    colors = LinearSegmentedColormap.from_list('gain',['#c17a56','#f7f6f1','#63a89b'])
    norm = Normalize(-65,65,clip=True)
    for x,(_,study,elapsed,_) in enumerate(STUDIES):
        group = stats[x]
        if len(group['genes']) < 1 or group['mae']['no_change'] <= 0:
            raise ValueError('Invalid independent evaluation denominator')
        ax.text(x+.5,-.10,f"{study}\n{elapsed}\n{len(group['genes'])} genes",ha='center',va='bottom',
                fontsize=10,linespacing=1.2,color='#192f38')
        for y,(_,key) in enumerate(MODELS):
            available = key in group['mae']
            introduced = 5 if key=='flat90_erk_attenuated' else (3 if key in ('flat90_transient','zeisel_half_linear') else 0)
            if not available and x>=introduced:
                raise ValueError('Missing registered model score '+key)
            if available:
                gain = 100*(1-group['mae'][key]/group['mae']['no_change'])
                shade,label = colors(norm(gain)),f'{gain:+.1f}%'
            else:
                shade,label = '#eceeea','—'
            ax.add_patch(Rectangle((x+.017,y+.025),.966,.94,facecolor=shade,edgecolor='white',linewidth=.5))
            ax.text(x+.5,y+.5,label,color='#192f38',ha='center',va='center',fontsize=11.5)
    ax.set_xlim(0,len(STUDIES))
    ax.set_ylim(len(MODELS),0)
    ax.set_xticks([])
    ax.set_yticks([i+.5 for i in range(len(MODELS))],[name for name,_ in MODELS])
    ax.tick_params(axis='y',length=0,pad=9,labelsize=10)
    ax.spines[:].set_visible(False)
    ax.axvline(3,linewidth=1.3,color='#4e6266')
    ax.axvline(5,linewidth=1.3,color='#4e6266')
    ax.axhline(4,linewidth=1.,color='#899992')
    ax.text(1.5,-1.48,'Initial prospective tests',ha='center',color='#344d53',weight='bold',fontsize=10)
    ax.text(4.,-1.48,'After transient refinement',ha='center',color='#344d53',weight='bold',fontsize=10)
    ax.text(5.5,-1.48,'Final reserve',ha='center',color='#344d53',weight='bold',fontsize=10)
    fig.text(.035,.93,'Predicting EGF-responsive RNA in human MCF10A cells',fontsize=18,
             weight='bold',color='#192f38')
    fig.text(.035,.88,'Percentage reduction in mean absolute log₂ error relative to constant expression. Positive values favor the predictor.',
             fontsize=10.5,color='#314b52')
    fig.text(.035,.14,'Gross uses genes outside the previously reviewed antibody panel and time-matched PBS. Other studies use their own zero-hour RNA.',
             fontsize=9.2,color='#344d53')
    fig.text(.035,.10,'Kiselev has technical replicates. Amit has one array per time and shares investigators with Zeisel. Dashes mark predictors introduced after unblinding.',
             fontsize=9.2,color='#344d53')
    fig.text(.035,.06,'Measured genes have equal weight within each endpoint or complete time course. The native CDH1/FZR1 identity remains quarantined.',
             fontsize=9.2,color='#344d53')
    fig.savefig(path,dpi=150,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(RESULTS/'flat90_independent_rna_transfer.png'))
