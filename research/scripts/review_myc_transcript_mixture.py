"""Assess fixed nonnegative transcript or protein-group weights against the two late MYC signs."""
from hashlib import sha256
import argparse
import gzip
from itertools import groupby,product
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import linprog

from score_dusp6_gse282654 import SAMPLES
from score_flat90_transfer import RESULTS, read_json,require,save,sha
from score_myc_late_rna import REFS

PROTEIN={'Gross':1.519,'McLean':.803}
V24_SHA='b132411140ab5fefcf90283d8654ae8de48dc61dbf12731cd844f7f22f4040fa'


def ratios(means,protein):
    require(all(r['PBS']>0 and r['EGF']>=0 for r in means.values()),'Missing positive control support')
    if not means:
        return dict(in_bounds=None,range=None,ratios={})
    curves={k:v['EGF']/v['PBS'] for k,v in means.items()};lo,hi=min(curves.values()),max(curves.values())
    return dict(in_bounds=lo<=protein<=hi,range=[lo,hi],ratios=curves,
                equal_weights_fold=sum(r['EGF'] for r in means.values())/sum(r['PBS'] for r in means.values()))


def shared_weights(studies,protein_ratios):
    genes=sorted(set.intersection(*(set(rows) for rows in studies)))
    if not genes:
        return dict(feasible=None,common=[],weights={})
    # In each cohort the common production coefficients must give the observed EGF/PBS ratio.
    # Divide by the largest control stock for conditioning without changing the constraint.
    matrix=[[(s[g]['EGF']-r*s[g]['PBS'])/max(s[x]['PBS'] for x in genes) for g in genes]
            for s,r in zip(studies,protein_ratios,strict=True)]
    trial=linprog(np.zeros(len(genes)),A_eq=[*matrix,[1.]*len(genes)],b_eq=[0.]*len(studies)+[1.],bounds=(0.,1.),method='highs')
    require(trial.success or trial.status==2,'Solver did not establish feasibility or infeasibility')
    if trial.success:
        require(np.max(abs(np.asarray(matrix)@trial.x))<1e-7 and abs(sum(trial.x)-1)<1e-7,'Inconsistent fixed weights')
    return dict(feasible=trial.success,common=genes,weights=dict(zip(genes,trial.x.tolist())) if trial.success else {})


def translations(path):
    require(sha(path)==V24_SHA,'Original GENCODE protein translation release changed')
    mapped={}
    with gzip.open(path,'rt') as source:
        for is_header,lines in groupby(source,lambda s:s.startswith('>')):
            if is_header:
                fields=next(lines).rstrip().split('|');tx=fields[1]
            elif tx in REFS:
                protein=''.join(x.strip() for x in lines)
                require(len(protein)==int(fields[7]) and tx not in mapped,'Invalid MYC reference protein')
                mapped[tx]=dict(protein=fields[0][1:],length=len(protein),sequence_sha256=sha256(protein.encode()).hexdigest())
    require(set(mapped)==set(REFS),'Incomplete MYC coding references')
    return mapped


def cohort(samples,groups,target,translations):
    output={}
    for mode in ('transcripts','protein_groups'):
        keys={t:(t if mode=='transcripts' else f"{r['length']}aa_{r['sequence_sha256'][:12]}") for t,r in translations.items()}
        quantities={}
        for w in groups['EGF']+groups['PBS']:
            # Restrict the denominator of the protein plausibility test to observed reference transcripts.
            available=samples[w]
            table={}
            for t,k in keys.items():
                if t in available:
                    table[k]=table.get(k,0.)+available[t]
            quantities[w]=table
        shared=set.intersection(*(set(v) for v in quantities.values()))
        measurable=sorted(k for k in shared if min(v[k] for v in quantities.values())>=1.)
        def means(pbs,egf):
            return {k:{g:mean(quantities[w][k] for w in sampled) for g,sampled in [('PBS',pbs),('EGF',egf)]} for k in measurable}
        rows=means(groups['PBS'],groups['EGF'])
        omissions={}
        for p,e in product(groups['PBS'],groups['EGF']):
            if len(groups['PBS'])>1 and len(groups['EGF'])>1:
                reduced=means([w for w in groups['PBS'] if w!=p],[w for w in groups['EGF'] if w!=e])
                omissions[p+' / '+e]=ratios(reduced,target)
        output[mode]=dict(means=rows,supported=measurable,point=ratios(rows,target),omit_one_per_arm=omissions,
                          all_group_tpm=quantities)
    return output


def gross_sources():
    historical=read_json(RESULTS/'myc_late_rna_evaluation.json')
    groups={k:{arm:['GSM'+str(n) for n in next(r for r in c if r['hour']==24)[arm]] for arm in ('EGF','PBS')}
            for k,c in historical['groups'].items()}
    return {'GSM'+str(n):s['transcript_TPM'] for n,s in historical['samples'].items() if s['hour']==24},groups


def compare_mclean(mclean,reference):
    gross,gross_groups=gross_sources()
    g=cohort(gross,gross_groups['primary'],PROTEIN['Gross'],reference)
    m_groups={a:[s['GSM'] for s in SAMPLES if s['group']==a] for a in ('EGF','PBS')}
    m=cohort(mclean,m_groups,PROTEIN['McLean'],reference)
    joint={mode:shared_weights([g[mode]['means'],m[mode]['means']],[PROTEIN['Gross'],PROTEIN['McLean']]) for mode in g}
    return dict(gross_clean=g,gross_all_nominal=cohort(gross,gross_groups['all_nominal'],PROTEIN['Gross'],reference),
                mclean=m,joint=joint)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('translations',type=Path);cli.add_argument('mclean',type=Path)
    cli.add_argument('output',type=Path);args=cli.parse_args()
    reference=translations(args.translations);quant=read_json(args.mclean)
    cohorts=compare_mclean({w:r['MYC_tpm'] for w,r in quant['samples'].items()},reference)
    save(args.output,dict(cohorts=cohorts,reference=reference,protein_observations=PROTEIN,
                          source_sha256={p.name:sha(p) for p in [args.translations,args.mclean,RESULTS/'myc_late_rna_evaluation.json']},
                          reviewer_sha256=sha(Path(__file__))))
