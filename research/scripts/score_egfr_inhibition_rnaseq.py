"""Test a frozen EGFR kinase intervention on an independently sequenced 24-hour MCF10A endpoint."""
import argparse
from collections import defaultdict
from math import isfinite, log2
from pathlib import Path
from statistics import mean

from score_flat90_transfer import ROOT, RESULTS, REG, read_json, require, save, sha
from simulate_egfr_kinase_block import FREEZE, ROSTER, adjusted_rates
from fit_erk_rna_response import background, solve
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling_sparse import ConcentrationRHS

PLAN=ROOT/'docs/EGFR_INHIBITION_RNA_SEQ_PROTOCOL.md'
MYC=RESULTS/'egfr_kinase_block_myc_rna.json'
MATRIX_SHA='2b416fdfe2cf9937891330e98434ba626201a2f87f8a2f4250e78e473f7f1b47'


def ratio_forecast(treated,untreated,matched):
    return treated-untreated if matched else treated


def resolved_rows(rows,owners,adjusted):
    by_gene=defaultdict(list)
    for symbol,effect,p,fdr in rows:
        if len(owners.get(symbol,()))==1:
            g=next(iter(owners[symbol]))
            by_gene[g].append((effect,p,fdr))
    eligible={}
    for g,items in by_gene.items():
        if len(items)!=1:
            continue
        effect,p,fdr=items[0]
        if (isinstance(effect,(int,float)) and isfinite(effect) and isinstance(p,(int,float)) and 0<=p<=1
                and (not adjusted or isinstance(fdr,(int,float)) and 0<=fdr<=1)):
            eligible[g]=effect
    return eligible


def myc_forecast():
    # Reuse the sealed full-cell perturbation and independently replay the sampled protein in the same solve.
    full=read_json(FREEZE)
    primary=full['runs']['forecast-24-current-1e-08.json.gz']
    source,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    require(primary['minutes']==full['minutes'],'Unexpected registered sample clocks')
    rhs=ConcentrationRHS(source,primary['medium_nM'])
    state=solve(rhs,rhs.initial_state,[0,1440],1e-8).y[:,-1]
    target=rhs.species.index('m_MYC')
    protein=rhs.species.index('cMyc')
    slot=full['minutes'].index(1440)
    forecasts={}
    native={key:v['baseline'] for key,v in primary['kinase_rates'].items()}
    for name,arm in primary['arms'].items():
        for key,value in adjusted_rates(native,arm['affected'],arm['retention']).items():
            rhs.roadrunner[key]=value
        final=solve(rhs,state.copy(),[0,1440],1e-8).y[:,-1]
        require(abs(final[protein]/state[protein]-arm['protein_folds']['MYC'][slot])<1e-6,
                'MYC protein fails independent full-model replay')
        forecasts[name]=log2(final[target]/state[target])
    return dict(conditioning_h=24,minutes=1440,rna_log2=forecasts,forecast_parent_sha256=sha(FREEZE),
                protocol_sha256=sha(PLAN),scorer_sha256=sha(Path(__file__)))


def score(workbook):
    # The study's workbook uses gene names. Ambiguous or duplicate owners stay outside every panel.
    import openpyxl
    require(sha(workbook)==MATRIX_SHA,'Changed human RNA-seq workbook')
    frozen=read_json(FREEZE)
    supplemental=read_json(MYC)
    require(sha(PLAN)==supplemental['protocol_sha256'] and sha(Path(__file__))==supplemental['scorer_sha256'] and
            sha(FREEZE)==supplemental['forecast_parent_sha256'],'Changed supplemental predictor')
    roster=read_json(ROSTER)
    aliases=read_json(REG)['genes']
    owners=defaultdict(set)
    for g in roster['target_ids']:
        for sym in aliases[g]['accepted_symbols']:
            owners[sym].add(g)
    for g in ('MYC','PLK1','BIRC5'):
        owners[g].add(g)
    book=openpyxl.load_workbook(workbook,read_only=True,data_only=True)
    sheet=book['Sheet1']
    rows=sheet.values
    require(next(rows)==('Gene Symbol','log2FoldChange','p-value','p-adj') and sheet.max_row==23369,
            'RNA-seq fold scale or row membership changed')
    selected=[r for r in rows if r[0] in owners]
    book.close()
    observed=resolved_rows(selected,owners,False)
    require(observed['PLK1']<0 and observed['BIRC5']<0,'RNA-seq treatment direction cannot be confirmed')
    slot=frozen['minutes'].index(1440)
    predictions={'constant':{g:0. for g in (*roster['target_ids'],'MYC')}}
    for r in frozen['runs'].values():
        if r['tolerance']!=1e-8 or r['protein_scenario']!='current':
            continue
        for name,arm in r['arms'].items():
            if name=='untreated':
                continue
            for matched in (True,False):
                key=f'{r["conditioning_h"]}h_{name}_'+('matched' if matched else 'own_start')
                predict={g:ratio_forecast(v[slot],r['arms']['untreated']['rna_log2'][g][slot],matched)
                         for g,v in arm['rna_log2'].items()}
                if r['conditioning_h']==24:
                    predict['MYC']=ratio_forecast(supplemental['rna_log2'][name],supplemental['rna_log2']['untreated'],matched)
                predictions[key]=predict
    panels={'all':list(roster['target_ids']),'persistent':roster['repeat_misses'],'MYC':['MYC']}
    summaries={}
    for name,curve in [('finite_p',observed),('finite_adjusted_p',resolved_rows(selected,owners,True))]:
        summaries[name]={}
        for label,group in panels.items():
            scores={}
            for model,predict in predictions.items():
                gene_set=sorted(set(group)&curve.keys()&predict.keys())
                losses=[abs(predict[g]-curve[g]) for g in gene_set]
                scores[model]=dict(n=len(losses),mae=mean(losses) if losses else None,
                                   wins=sum(err<abs(curve[g]) for err,g in zip(losses,gene_set)))
            summaries[name][label]=scores
    array=read_json(RESULTS/'egfr_kinase_block_gse23135_score.json.gz')['assay_scores']['primary']['observed_log2']
    pairs={g:[v[8],observed[g]] for g,v in array.items() if v[8] is not None and g in observed}
    return dict(observed_log2=observed,predicted_log2=predictions,assay_rows=selected,summaries=summaries,
                independent_24h_pairs=pairs,workbook_sha256=MATRIX_SHA,forecast_sha256=sha(FREEZE),
                myc_forecast_sha256=sha(MYC),scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('freeze-myc')
    study=sub.add_parser('score')
    study.add_argument('workbook',type=Path)
    args=p.parse_args()
    if args.action=='freeze-myc':
        save(MYC,myc_forecast())
    else:
        save(RESULTS/'egfr_inhibition_24h_rnaseq_score.json.gz',score(args.workbook))
