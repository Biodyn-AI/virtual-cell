"""Plot the checked Carrera FOXO3 measurements, frozen curves and locus sensitivity."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from review_carrera_rna import MINUTES,RESULTS,document,fixed_forecasts


def plot(output):
    review=document(RESULTS/'carrera_independent_score_review.json.gz')
    pool=document(RESULTS/'foxo3_locus_stock.json')
    isoforms=document(RESULTS/'foxo3_locus_transcripts.json')
    if any(x['manifest_sha256']!=review['manifest_sha256'] for x in (pool,isoforms)):
        raise ValueError('Different Carrera measurements in the plotted records')
    _,genes,curves,_,_=fixed_forecasts()
    row=genes.index('FOXO3')
    measured=review['genes']['FOXO3']['observed_log2']
    if not review['genes']['FOXO3']['eligible']:
        raise ValueError('FOXO3 lacks complete primary measurements')
    guides=pool['normalizations']['primary']['guides']
    np.testing.assert_allclose(measured,guides['guide_balanced']['FOXO3'])
    figure,axes=plt.subplots(1,3,figsize=(13,4.7),sharex=True)
    for axis,title in zip(axes,['Guide-specific measurements','Frozen RNA forecasts','Locus and transcript estimates']):
        axis.set_title(title,loc='left',fontweight='bold',fontsize=12,pad=13)
        axis.axhline(0,color='#a5aaa9',linewidth=.8)
        axis.set_xticks(MINUTES)
        axis.set_xlabel('Minutes after EGF')
        axis.spines[['top','right']].set_visible(False)
        axis.grid(axis='y',color='#dfe3e1',linewidth=.6)
        axis.set_axisbelow(True)
        axis.plot(MINUTES,measured,'o-',color='#173d4f',label='FOXO3, guide-balanced',lw=2.4,zorder=5,ms=5)
    for name,label,color in [('NT1_rep1','NT1 replicate 1','#55a186'),('NT1_rep2','NT1 replicate 2','#b37237'),
                             ('NT2','NT2','#8672a9')]:
        axes[0].plot(MINUTES,guides[name]['FOXO3'],'.--',label=label,color=color,lw=1.4)
    for arm,label,color,style in [('parent','Parent model','#878f96','--'),
            ('foxo3_suppression','Suppression','#bd6d4d','-'),('foxo3_clearance','Faster RNA turnover','#a34447',':'),
            ('pulse','RPB1 pulse to RNA','#56947f','--'),('four_study_empirical','Four-study RNA mean','#806699','-.')]:
        axes[1].plot(MINUTES,curves[arm][row],style,label=label,color=color,lw=1.7)
    axes[2].plot(MINUTES,guides['guide_balanced']['pooled'],'s--',color='#a3764a',ms=4,label='FOXO3 + FOXO3B')
    transcripts=isoforms['methods']['primary']['transcripts']
    for color,(tx,rec) in zip(['#6e9f94','#b27e83','#8f78a4'],[(t,r) for t,r in sorted(transcripts.items())
                               if r['eligible'] and r['gene']=='FOXO3']):
        axes[2].plot(MINUTES,rec['log2_by_guide']['guide_balanced'],'.:',label=tx,color=color,lw=1.5)
    axes[0].set_ylabel('RNA change from own baseline, log₂')
    # Shared scales allow visual comparison while preserving an observed isoform extreme.
    low=min(a.get_ylim()[0] for a in axes)
    high=max(a.get_ylim()[1] for a in axes)
    for axis in axes:
        axis.set_ylim(low,high)
        axis.legend(loc='upper left',bbox_to_anchor=(0,-.20),frameon=False,fontsize=8,handlelength=2)
    figure.suptitle('FOXO3 RNA after EGF in MCF10A cells',x=.065,ha='left',fontweight='bold',fontsize=16)
    figure.subplots_adjust(left=.07,right=.985,top=.82,bottom=.40,wspace=.23)
    figure.text(.07,.025,'E-MTAB-9881 · 20 ng/mL EGF after 48 h withdrawal · polyadenylated exonic RNA, cellular fraction disputed',
                fontsize=9,color='#4c5655')
    figure.savefig(output,dpi=170,bbox_inches='tight',facecolor='white')
    plt.close(figure)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path)
    plot(cli.parse_args().output)
