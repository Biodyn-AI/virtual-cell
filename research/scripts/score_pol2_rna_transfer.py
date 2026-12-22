"""Test the frozen polymerase-informed RNA model on mature gene abundance."""
import argparse
from hashlib import sha256
from math import isclose, isfinite, log2
from pathlib import Path

from fit_erk_rna_response import forecast
from fit_pol2_transient_promoters import FIT
from native_rna_coverage import RESULTS, read, write
from score_gupta_rna_stock import SCORE, evaluate, guide_contrasts, validate_forecast
from zeisel_precursor import MISSES


def paired_forecast(run,series,withdrawal,dose,minutes,paired):
    if (run['series']!=series or run['rna_minutes']!=minutes or run['deprivation_hours']!=withdrawal or
        not isclose(run['bolus_nM'],dose) or ('PBS' in run['all_state_precision'])!=paired or
        not all(isfinite(v) and v<=1 for v in run['all_state_precision'].values())):
        raise ValueError('Forecast clocks, treatment, reference or solver precision changed')
    return {g:[log2(x) for x in r['rna_fold']] for g,r in run['models']['erk_gene_gain'].items()}


def groups(observed, fit):
    return {'all':list(observed),'changed':list(fit['edits']),'persistent_misses':MISSES}


def metrics(arms,observed,panels):
    indices = list(range(1,len(next(iter(observed.values())))))
    return {name:evaluate(arms,observed,genes,indices) for name,genes in panels.items()}


def historical(xml_path,fit):
    xml = xml_path.read_text()
    if sha256(xml.encode()).hexdigest()!=fit['candidate_sha256']:
        raise ValueError('Use the frozen candidate model')
    genes = sorted(read(RESULTS/'pol2_transient_carrera.json.gz')['genes'])
    old = read(RESULTS/'flat90_new_protocol_parent.json.gz')
    record = {}
    for series in ('GSE14987','GSE33538'):
        source = read(RESULTS/('flat90_'+series.lower()+'_protocol_score.json.gz'))
        hours,ng = source['central_preparation']
        times = source['minutes']
        paired = source['reference']=='matched_pbs'
        run = forecast(xml,genes,series,protocol=(hours,.156*ng,times),paired=paired)
        new = paired_forecast(run,series,hours,.156*ng,times,paired)
        previous, = [r for r in old['scenarios'] if r['withdrawal_h']==hours and r['dose_ng_ml']==ng and series in r['series']]
        parent = {g:[log2(r[source['reference']][old['minutes'].index(t)]) for t in times] for g,r in previous['genes'].items()}
        arms = {'parent':parent,'candidate':new,'constant':{g:[0.]*len(times) for g in genes}}
        record[series] = dict(summaries=metrics(arms,source['observed_log2'],groups(source['observed_log2'],fit)),
                              precision=run['all_state_precision'],predicted_log2=new)
    late = read(RESULTS/'pol2_transient_24h.json.gz')
    new = paired_forecast(late,'GSE282654',18,1.56,[0,1440],True)
    mclean = read(RESULTS/'flat90_transient_development_audit.json.gz')
    gross = read(RESULTS/'flat90_gse152409_score.json.gz')
    old_late = mclean['predicted_log2']['flat90_transient']
    arms = {'parent':{g:[0.,old_late[g]] for g in genes},'candidate':new,'constant':{g:[0.,0.] for g in genes}}
    for series,observations in [('GSE282654',mclean['observed_log2']),('GSE152409',{g:r['observed_log2'][1]
                                for g,r in gross['genes'].items() if r.get('observed_log2')})]:
        known = {g:[0.,observations[g]] for g in genes if g in observations and observations[g] is not None}
        record[series] = dict(summaries=metrics(arms,known,groups(known,fit)),precision=late['all_state_precision'])
    return record


def carrera(fit):
    primary = read(SCORE)
    genes = read(RESULTS/'flat90_gupta_stock_freeze.json')['target_ids']
    new = RESULTS/'pol2_transient_carrera.json.gz'
    parent = RESULTS/'flat90_nuclear_proxy_parent.json.gz'
    if sha256(new.read_bytes()).hexdigest()!=fit['carrera_sha256']:
        raise ValueError('Independent RNA forecast differs from its freeze')
    arms = {'parent':validate_forecast(read(parent),genes),'candidate':validate_forecast(read(new),genes),
            'constant':{g:[0.]*4 for g in genes}}
    records = primary['genes']
    eligible = {g:r for g,r in records.items() if r['eligible']}
    panels = groups(eligible,fit)
    outcomes = {}
    for method,field in [('primary','tpm'),('estimated_counts','estimated_counts'),('unscaled_TPM','tpm')]:
        factors = primary['summary'][method]['size_factors']
        curves = {g:guide_contrasts(r[field],factors) for g,r in eligible.items()}
        if method=='primary' and any(v!=records[g]['observed'] for g,v in curves.items()):
            raise ValueError('Primary guide and normalization replay failed')
        outcomes[method]={label:metrics(arms,{g:v[label] for g,v in curves.items()},panels) for label in
                          ('guide_balanced','NT1','NT2','NT1_rep1','NT1_rep2')}
    genes_report = {g:dict(predicted=arms['candidate'][g],parent=arms['parent'][g],observed=r['observed']['guide_balanced']) for g,r in eligible.items()}
    return dict(summary=outcomes,genes=genes_report,original_score_sha256=sha256(SCORE.read_bytes()).hexdigest(),
                frozen_prediction_sha256=fit['carrera_sha256'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    subs=cli.add_subparsers(dest='action',required=True)
    sub=subs.add_parser('historical')
    sub.add_argument('xml',type=Path)
    subs.add_parser('carrera')
    args=cli.parse_args()
    fit=read(FIT)
    record = historical(args.xml,fit) if args.action=='historical' else carrera(fit)
    write(RESULTS/('pol2_transient_'+args.action+'_transfer.json.gz'),record)
