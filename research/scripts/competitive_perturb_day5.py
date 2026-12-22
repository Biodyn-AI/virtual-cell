"""Forecast five-day RNA from independent donors and score a new matched-dose MCF7 dataset."""
import argparse
import csv
import gzip
from hashlib import sha256
from pathlib import Path

import numpy as np

from competitive_perturb_challenge import common_panel, paired_robustness
from competitive_perturb_donor import donor_response
from competitive_perturb_score import relative_occupancy
from lineage_clock import load, save
from rb_rna_clock import checked, cohort_contrast, soft_samples

COUNTS='GSE336801_RNAseq_MCF7_ZR_Par_RBKO_Palbo_rawcounts.csv.gz'
SOURCES={
    COUNTS:'4c1ee2f02462f439fe29976417cca8c648569f8668610e285ea9205749abad0b',
    'GSE336801_family.soft.gz':'bc104366e38e1e64ec0463142ead4aadbaad20d661f28d30a30eb0b2afd93821',
}


def late_donor(native,prior,dose,kd):
    adjusted=prior*relative_occupancy(dose,1.,kd)
    return adjusted,(native+adjusted)/2.


def freeze(bankfile,predfile,scorefile,refs):
    # Only earlier studies enter the forecast, including the already-scored separate 1 µM day-five cohort.
    bank=load(bankfile)
    kd=bank['effective_concentration']['MCF7']['concentration_uM']
    rows=load(scorefile)['genes']['MCF7_120h']
    published=load(predfile)['predictions']['0.5']
    forecasts={k:published[k] for k in ('prnet','prnet_zero_dose_corrected','lincs_measured')}
    native={g:v['forecast']['virtual_cell'] for g,v in rows.items() if 'virtual_cell' in v['forecast']}
    donor={g:donor_response(curve,.5,120.) for g,curve in bank['cell_response']['MCF7'].items()}
    prior={g:v['observed'] for g,v in rows.items()}
    forecasts.update(native=native,line_adjusted=native,donor_24h=donor,
                     blend_24h={g:(value+donor[g])/2 if g in donor else value for g,value in native.items()},
                     day5_donor=prior,day5_scaled={g:v*relative_occupancy(.5,1.,kd) for g,v in prior.items()},
                     day5_blend={g:late_donor(value,prior[g],.5,kd)[1] for g,value in native.items() if g in prior})
    older=load(refs/'rb_rna_lineage_frozen.json.gz')['lines']['MCF7']
    for name in ('wt_donor_025','wt_donor_05','genentech_24','genentech_96'):
        forecasts[name]={g:v['by_day']['2'][name] for g,v in older.items()}
    forecasts['two_donor_mean']={g:np.log2((2**forecasts['wt_donor_025'][g]+2**forecasts['wt_donor_05'][g])/2.)
                                 for g in older}
    forecasts['constant']={g:0. for g in set.union(*(set(v) for v in forecasts.values()))}
    return dict(line='MCF7',dose_uM=.5,hours=120,prior_day5_dose_uM=1.,prior_series='GSE235350',
                source_hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in (bankfile,predfile,scorefile)},
                forecasts=forecasts,groups=bank['correlation_groups'])


def receiving(raw):
    samples=soft_samples(raw,'GSE336801',SOURCES)
    selected=[s for s in samples if s['cell line']=='MCF7' and s['genotype']=='Parent']
    names=[f'MCF7 Parent {arm} RNAseq rep {i}' for arm in ('DMSO','palbociclib') for i in (1,2,3)]
    if sorted(s['title'] for s in selected)!=sorted(names): raise ValueError('Unexpected six parental MCF7 cultures')
    columns=[f'MCF7M_Par_{arm}_R{i}' for arm in ('DMSO','Palbo') for i in (1,2,3)]
    with gzip.open(checked(raw,COUNTS,SOURCES),'rt') as stream:
        reader=csv.reader(stream)
        header=next(reader)
        if any(header.count(name)!=1 for name in columns): raise ValueError('Nonunique RNA count column')
        index=[header.index(name) for name in columns]
        genes=[]; counts=[]
        for row in reader:
            genes.append(row[0]);counts.append([int(row[i]) for i in index])
    return genes,np.asarray(counts),columns


def score(raw,frozen):
    document=load(frozen); methods=document['forecasts']
    symbols,counts,columns=receiving(raw)
    observed,factors=cohort_contrast(symbols,counts,3,'median_ratio')
    shared,comparison=common_panel(observed,methods)
    competitors=[k for k in methods if k not in ('native','line_adjusted','blend_24h','day5_blend')]
    best=min(competitors,key=lambda k:comparison[k]['mae'])
    replicate={g:[] for g in shared}
    for control in range(3):
        for drug in range(3):
            keep=[i for i in range(6) if i not in (control,drug+3)]
            means,_=cohort_contrast(symbols,counts[:,keep],2,'median_ratio')
            for gene in shared:replicate[gene].append(means.get(gene))
    replicate={g:v for g,v in replicate.items() if None not in v}
    paired={c:paired_robustness(shared,observed,replicate,methods,document['groups'],c)
            for c in dict.fromkeys(('native','constant',best))}
    native_methods={k:v for k,v in methods.items() if k not in ('prnet','prnet_zero_dose_corrected','lincs_measured','donor_24h')}
    native_genes,native_panel=common_panel(observed,native_methods)
    wide={k:methods[k] for k in ('constant','prnet','prnet_zero_dose_corrected','lincs_measured','day5_donor','day5_scaled','donor_24h')}
    wide_genes,wide_panel=common_panel(observed,wide)
    coverage=methods['constant'].keys()&observed.keys()
    held={g:dict(observed=observed[g],forecast={k:v[g] for k,v in methods.items() if g in v}) for g in sorted(coverage)}
    return dict(forecast_sha256=sha256(frozen.read_bytes()).hexdigest(),raw_hashes=SOURCES,columns=columns,
                normalization_factors=factors,shared=shared,metrics=comparison,strongest_comparator=best,
                paired=paired,native_genes=native_genes,native_panel=native_panel,
                common_landmarks=wide_genes,landmark_panel=wide_panel,genes=held)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    fit=sub.add_parser('freeze')
    for field in ('bank','prnet','previous','refs','output'):fit.add_argument(field,type=Path)
    run=sub.add_parser('score')
    for field in ('raw','frozen','output'):run.add_argument(field,type=Path)
    args=parser.parse_args()
    if args.command=='freeze':
        save(args.output,freeze(args.bank,args.prnet,args.previous,args.refs))
    else:
        save(args.output,score(args.raw,args.frozen))
