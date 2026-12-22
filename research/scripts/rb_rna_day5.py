"""Test a late change in RNA production against independent 120-hour MCF7 cultures."""
import argparse
from pathlib import Path

import numpy as np
from fit_palbo_rna_synthesis import serial_fraction
from hms48_source import digest
from lineage_clock import load, save
from rb_rna_clock import checked, cohort_contrast, matrix, soft_samples, summary, REFERENCE_HASH
from rb_rna_lineage import production_stages, two_stage_fold

GEO='GSE235350'
SOURCES={GEO+'_family.soft.gz':'e7f6358a14a46e08e1e6195de8b7ca71a21c632f796d96b27942971bd0725e11',
    GEO+'_raw_counts_GRCh38.p13_NCBI.tsv.gz':'760b14d9ff857b6733e973c0810345e4809333ca25522bce54c11ce935c8537b'}
PRIOR={'rb_rna_lineage_scores.json.gz':'73fad1d0abc8a45f65563552781a49e6fcce4d2fc026666c048560b1fb8e20cd',
       'rb_rna_lineage_frozen.json.gz':'8a1b51ce50149d61e5bb332e29b5a44c90bc10b9a68da4fe74bad771026b37a6'}


def three_stage_fold(first, second, third, hours, half):
    base=2.**two_stage_fold(first,second,hours,half)
    return float(np.log2(base+(third-second)*serial_fraction(max(hours-48.,0.),half)))


def terminal_factor(first, second, day7, half):
    base=2.**two_stage_fold(first,second,168.,half)
    return float(np.clip(second+(2.**day7-base)/serial_fraction(120.,half),1/16,16.))


def freeze(refs):
    old=load(checked(refs,'rb_rna_lineage_frozen.json.gz',PRIOR))['lines']['MCF7']
    assay=load(checked(refs,'rb_rna_lineage_scores.json.gz',PRIOR))
    half=load(checked(refs,'palbociclib_gene_synthesis_fit.json.gz',REFERENCE_HASH))['genes']
    curves=load(checked(refs,'rb_response_frozen.json.gz',REFERENCE_HASH))['all_doses']['forecasts']['24']
    grid=sorted(float(x) for x in curves)
    scales={}
    for m in ('native_scale','occupancy'):
        loss=[1.-2.**curves[str(x)][m] for x in grid]
        before,after=np.interp(np.log([.5,1.]),np.log(grid),loss)
        scales[m]=float(after/before)
    genes={}
    for g,r in old.items():
        pred=r['by_day']['2'].copy()
        first,second=r['production']
        h=half[g]['half_minutes']/60.
        y2,y7=[assay['panels']['MCF7'][d]['median_ratio']['genes'].get(g,{}).get('observed',pred['two_stage'])
               for d in ('2','7')]
        pred['two_stage']=two_stage_fold(first,second,120.,h)
        a,b=production_stages(pred['hafner_24'],y2,h)
        pred.update(observed_day2=y2,observed_day7=y7,interpolate_log=(2*y2+3*y7)/5,
                    interpolate_stock=float(np.log2((2*2.**y2+3*2.**y7)/5)),
                    third_stage=three_stage_fold(first,second,terminal_factor(first,second,y7,h),120.,h),
                    third_stage_refit=three_stage_fold(a,b,terminal_factor(a,b,y7,h),120.,h))
        pred['interp_genentech']=(pred['interpolate_log']+pred['genentech_96'])/2.
        for name in ('interpolate_log','third_stage','third_stage_refit'):
            for method,scale in scales.items():
                pred[name+'_'+method]=float(np.log2(np.clip(1.+scale*(2.**pred[name]-1),1/16.,16.)))
        genes[g]=pred
    return dict(genes=genes,ids=assay['gene_ids'],training_sha256=PRIOR,scales=scales)


def score(raw,model):
    design=soft_samples(raw,GEO,SOURCES)
    samples=[r['accession'] for arm in ('control','palbociclib [1 µM]') for r in design if r['treatment']==arm]
    if len(samples)!=6 or len(set(samples))!=6:
        raise ValueError('Expected three control and three treated libraries')
    features,counts=matrix(raw,GEO+'_raw_counts_GRCh38.p13_NCBI.tsv.gz',samples,SOURCES)
    panels={}
    for norm in ('median_ratio','CPM'):
        panels[norm]={}
        for omitted in [None,*range(6)]:
            keep=[i for i in range(6) if i!=omitted]
            obs,factors=cohort_contrast(features,counts[:,keep],sum(i<3 for i in keep),norm)
            rows={g:dict(observed=obs[n],forecast=model['genes'][g]) for g,n in model['ids'].items() if n in obs}
            key='all' if omitted is None else 'omit_'+samples[omitted]
            panels[norm][key]=dict(n=len(rows),scores=summary(rows),factors=factors)
            if omitted is None:
                panels[norm][key]['genes']=rows
    return dict(panels=panels,samples=samples,source_sha256=SOURCES)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','score'))
    for k in ('raw','reference_or_freeze','out'):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    if a.stage=='freeze':
        result=freeze(a.reference_or_freeze)
    else:
        result=score(a.raw,load(a.reference_or_freeze))
        result['forecast_sha256']=digest(a.reference_or_freeze)
    save(a.out,result)
