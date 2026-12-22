"""Score frozen donor controls, cell-specific doses and paired sensitivities in an untouched lab."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from competitive_perturb_donor import donor_response, forecast_gene
from competitive_perturb_score import metrics, michigan
from lineage_clock import load, save
from rb_rna_clock import checked, cohort_contrast, matrix, soft_samples
from rb_rna_day5 import SOURCES as DAY5

CHART={'GSE297939_20241206.conditionPALBOvsDMSO.DESeq.tsv.gz':'7eeb0420d5bbc70da2a358af721e4b3ec07a39125093c902c44ec3e169bb20fc',
       'GSE297939_20250318.DESeq2.PALBOvDMSO.FPKM.tsv.gz':'36d2baeb46649e9dcdfd6e8bda4f6a02b7f3e9471ec43ab952c33415f87aa3f9'}


def charting(raw):
    names=list(CHART)
    with gzip.open(checked(raw,names[0],CHART),'rt') as src:
        table=list(csv.DictReader(src,delimiter='\t'))
    symbols=Counter(row['gene_symbol'] for row in table)
    gene_ids={}; observed={}
    for row in table:
        symbol=row['gene_symbol']
        if symbols[symbol]!=1 or symbol in ('NA','') or float(row['baseMean'])<10: continue
        try: value=float(row['log2FoldChange'])
        except ValueError: continue
        if np.isfinite(value):
            observed[symbol]=value; gene_ids[row['gene_id']]=symbol
    sensitivity={}
    with gzip.open(checked(raw,names[1],CHART),'rt') as src:
        reader=csv.DictReader(src,delimiter='\t')
        c=[n for n in reader.fieldnames if n.startswith('DMSO_S')]
        t=[n for n in reader.fieldnames if n.startswith('PALBO_S')]
        if len(c)!=3 or len(t)!=3:raise ValueError('Expected six biological libraries')
        for row in reader:
            symbol=gene_ids.get(row['ensembl.gene'])
            if symbol is None: continue
            x=np.array([float(row[k]) for k in c]); y=np.array([float(row[k]) for k in t])
            sensitivity[symbol]=[float(np.log2((np.delete(y,i).mean()+.1)/(np.delete(x,j).mean()+.1)))
                                 for i in range(3) for j in range(3)]
    return observed,sensitivity


def day5_replicates(raw,refs):
    model=load(refs/'rb_rna_day5_frozen.json.gz')
    design=soft_samples(raw,'GSE235350',DAY5)
    samples=[x['accession'] for arm in ('control','palbociclib [1 µM]') for x in design if x['treatment']==arm]
    features,counts=matrix(raw,'GSE235350_raw_counts_GRCh38.p13_NCBI.tsv.gz',samples,DAY5)
    output={g:[] for g in model['ids']}
    for i in range(3):
        for j in range(3):
            keep=[k for k in range(6) if k not in (i,j+3)]
            by_id,_=cohort_contrast(features,counts[:,keep],2,'median_ratio')
            for g,gid in model['ids'].items():output[g].append(by_id.get(gid))
    return {g:v for g,v in output.items() if None not in v}


def paired_robustness(genes,observed,replicates,forecasts,groups,competitor):
    # All methods see precisely the same observations in each module or well resample.
    obs=np.array([observed[g] for g in genes]); n=len(genes)
    tags=np.array([groups.get(g,-1) for g in genes]); labels=np.unique(tags)
    index=np.random.default_rng(8971).integers(len(labels),size=(2000,len(labels)))
    counts=np.stack([(tags==label).sum() for label in labels])
    group_den=counts[index].sum(axis=1)
    arrays={k:np.array([row[g] for g in genes]) for k,row in forecasts.items()}
    rep_genes=[i for i,g in enumerate(genes) if g in replicates]
    out={}
    for method,values in arrays.items():
        delta=np.abs(values-obs)-np.abs(arrays[competitor]-obs)
        group_sum=np.array([delta[tags==label].sum() for label in labels])
        scores=group_sum[index].sum(axis=1)/group_den
        item=dict(paired_difference=float(delta.mean()),n=n,n_groups=len(labels),
                  module_percentiles=np.quantile(scores,[.025,.975]).tolist())
        if rep_genes:
            measured=np.asarray([replicates[genes[i]] for i in rep_genes])
            diff=(np.abs(values[rep_genes,None]-measured)-np.abs(arrays[competitor][rep_genes,None]-measured)).mean(axis=0)
            item['leave_one_each_arm']=[float(diff.min()),float(diff.max())]
            item['n_replicate_genes']=len(rep_genes)
        out[method]=item
    return out


def common_panel(observed, forecasts):
    genes=sorted(set.intersection(set(observed),*(set(values) for values in forecasts.values())))
    if not genes: raise ValueError('No common genes for this comparison')
    truth=[observed[g] for g in genes]
    return genes,{name:metrics(truth,[values[g] for g in genes]) for name,values in forecasts.items()}


def challenge(raw,bankfile,prfile,basefile,exports,refs):
    bank=load(bankfile); pr=load(prfile)['predictions']; base=load(basefile)['genes']
    day5=load(refs/'rb_rna_day5_scores.json.gz')['panels']['median_ratio']['all']['genes']
    original=load(refs/'rb_rna_lineage_frozen.json.gz')['lines']
    mich=michigan(raw); new,chart_reps=charting(raw); late_reps=day5_replicates(raw,refs)
    published=json.loads((exports/'T47D-published.json').read_bytes())
    t24=dict(zip(published['gene_order'],published['log2_treated_over_vehicle'][published['hours'].index(24)]))
    cases=[('MCF7',16,.075),('T47D',16,.04),('MCF7',48,.5),('T47D',48,.5),('MCF7',120,1.),('T47D',24,1.)]
    panels={}; held_rows={}
    for line,hour,dose in cases:
        tag=f'{line}_{hour}h'; new_lab=hour==24
        if new_lab:
            obs=new; repl=chart_reps; native=t24
        else:
            rows=base[tag]; obs={g:v['observed'] for g,v in rows.items()}
            native={g:v['forecast']['virtual_cell'] for g,v in rows.items() if 'virtual_cell' in v['forecast']}
            repl={g:v[1:] for g,v in mich[line].items()} if hour==16 else late_reps if hour==120 else {}
        empirical=bank['cell_response'][line]
        other=bank['cell_response']['MCF7' if line=='T47D' else 'T47D']
        effective=bank['effective_concentration'][line]['concentration_uM']
        forecasts={k:v.copy() for k,v in pr[str(dose)].items() if k!='prnet_sampled'}
        forecasts['constant']={g:0. for g in obs}
        forecasts['matched_donor']={g:donor_response(profile,dose,hour) for g,profile in empirical.items()}
        forecasts['nearest_dose']={g:donor_response(profile,dose,hour,True) for g,profile in empirical.items()}
        forecasts['two_line_consensus']={g:(v+donor_response(other[g],dose,hour))/2 for g,v in forecasts['matched_donor'].items() if g in other}
        genes=native.keys()&obs.keys(); rules={g:forecast_gene(native[g],empirical.get(g),dose,hour,effective) for g in genes}
        for method in ('native','line_adjusted','blend'):
            forecasts[method]={g:values[method] for g,values in rules.items()}
        prior={g:y['by_day']['2'] for g,y in original[line].items()}
        forecasts['genentech_24']={g:v['genentech_24'] for g,v in prior.items()}
        forecasts['wt_donor_025']={g:v['wt_donor_025'] for g,v in prior.items()}
        forecasts['two_donor_mean']={g:float(np.log2((2**v['wt_donor_025']+2**v['wt_donor_05'])/2)) for g,v in prior.items()}
        if hour==120:
            forecasts['day5_interpolation']={g:r['forecast']['interpolate_log'] for g,r in day5.items()}
        # Direct-only intersections keep missing RNA donor values from silently receiving zeros.
        shared,summary=common_panel(obs,forecasts)
        published_genes=sorted(genes&forecasts['prnet'].keys())
        ext=['prnet','prnet_zero_dose_corrected','lincs_measured','matched_donor','nearest_dose','two_line_consensus','genentech_24','wt_donor_025','two_donor_mean']
        if hour==120:ext.append('day5_interpolation')
        groups=bank['correlation_groups']
        best=min(ext,key=lambda k:summary[k]['mae'])
        panels[tag]=dict(complete_donor_genes=shared,n_prnet_virtual_measurable=len(published_genes),
            n_matched_donor_direct=len(set(shared)&empirical.keys()),metrics=summary,strongest_external=best,
            paired={c:paired_robustness(shared,obs,repl,forecasts,groups,c) for c in ('constant','native',best)})
        # Also retain the result on *every* shared landmark and the wider coverage for available methods.
        panels[tag]['all_shared']={k:metrics([obs[g] for g in published_genes if g in v],[v[g] for g in published_genes if g in v]) for k,v in forecasts.items()}
        panels[tag]['wide']={k:metrics([obs[g] for g in sorted(obs.keys()&v.keys())],[v[g] for g in sorted(obs.keys()&v.keys())]) for k,v in forecasts.items()}
        wide_methods=('constant','prnet','prnet_zero_dose_corrected','lincs_measured','matched_donor','nearest_dose','two_line_consensus')
        wide_genes,wide_scores=common_panel(obs,{k:forecasts[k] for k in wide_methods})
        panels[tag]['common_landmarks']={'genes':wide_genes,'metrics':wide_scores}
        supported=set(native)|set(forecasts['prnet'])|set(empirical)|set(other)
        held_rows[tag]={g:dict(observed=obs[g],predicted={k:v[g] for k,v in forecasts.items() if g in v}) for g in sorted(obs.keys()&supported)}
    return dict(frozen_sha256=sha256(bankfile.read_bytes()).hexdigest(),panels=panels,held=held_rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('raw','bank','prnet','previous','exports','refs','output'):p.add_argument(name,type=Path)
    a=p.parse_args();save(a.output,challenge(a.raw,a.bank,a.prnet,a.previous,a.exports,a.refs))
