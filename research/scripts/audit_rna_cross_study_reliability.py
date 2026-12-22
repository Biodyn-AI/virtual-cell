"""Freeze RNA targets supported by early external studies and assess their next independent forecasts."""
import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

from native_rna_coverage import RESULTS, read, write
from score_gupta_rna_stock import SCORE, guide_contrasts, validate_forecast
from score_pol2_rna_transfer import metrics
from summarize_flat90_evidence import errors
from zeisel_precursor import MISSES

EARLY = ('Kiselev_early','Lauriola_early','Wolfer_120min','Bossel_30_120min','Nuclear_30min')
FREEZE = RESULTS/'rna_early_reliability_freeze.json.gz'
PLAN = RESULTS.parent/'docs/RNA_CROSS_STUDY_RELIABILITY.md'


def supported(gains):
    return (len(gains)>=4 and all(isfinite(x) for x in gains) and sum(x>0 for x in gains)/len(gains)>=.75
            and median(gains)>=.01)


def freeze():
    prior = RESULTS/'flat90_five_cohort_gene_evidence.json.gz'
    genes = read(prior)['genes']
    paths = [prior]
    for series,label in [('gse14987','Wolfer_120min'),('gse33538','Bossel_30_120min'),('gse18938','Matrigel_36h')]:
        p = RESULTS/(f'flat90_{series}_'+('matrigel' if series=='gse18938' else 'protocol')+'_score.json.gz')
        paths.append(p)
        study = read(p)
        losses = study['scores']['20']['complete']['resolved']['losses'] if series=='gse18938' else study['central']['losses']
        for gene,r in losses.items():
            genes[gene]['measurements'][label] = dict(model_MAE=r['parent'],constant_MAE=r['no_change'],
                                                    improvement=r['no_change']-r['parent'])
    nuclear = RESULTS/'flat90_nuclear_challenge_score.json.gz'
    paths.append(nuclear)
    for gene,r in read(nuclear)['genes'].items():
        if r['primary']:
            genes[gene]['measurements']['Nuclear_30min'] = errors([r['observed_log2']],[r['forecast_log2']['parent']])
    parent = RESULTS/'flat90_nuclear_proxy_parent.json.gz'
    paths.append(parent)
    roster = read(RESULTS/'flat90_gupta_stock_freeze.json')['target_ids']
    reference = validate_forecast(read(parent),roster)
    retained = []
    predictions = {}
    for gene,row in genes.items():
        old = row['measurements']
        gains = [old[k]['improvement'] for k in EARLY if k in old]
        row['eligible_early_studies'] = len(gains)
        row['early_wins'] = sum(x>0 for x in gains)
        row['early_median_gain'] = median(gains) if gains else None
        if gene in roster:
            if supported(gains):
                retained.append(gene)
            predictions[gene] = reference[gene] if supported(gains) else [0.]*4
    if set(predictions)!=set(roster) or len(genes)!=90:
        raise ValueError('Expected the original identity-qualified target roster')
    return dict(study='E-MTAB-9881',early_studies=EARLY,genes=genes,selected=sorted(retained),predicted_log2=predictions,
                source_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in paths},
                protocol_sha256=sha256(PLAN.read_bytes()).hexdigest(),scorer_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def score():
    selection = read(FREEZE)
    if (sha256(PLAN.read_bytes()).hexdigest()!=selection['protocol_sha256']
        or sha256(Path(__file__).read_bytes()).hexdigest()!=selection['scorer_sha256']):
        raise ValueError('Changed criterion or scoring implementation')
    primary = read(SCORE)
    records = {g:r for g,r in primary['genes'].items() if r['eligible']}
    selected = set(selection['selected'])
    panels = {'all':list(records),'selected':sorted(selected),'others':sorted(set(records)-selected),'persistent_misses':MISSES}
    parent = validate_forecast(read(RESULTS/'flat90_nuclear_proxy_parent.json.gz'),selection['predicted_log2'])
    arms = {'constant':{g:[0.]*4 for g in parent},'selective':selection['predicted_log2'],'parent':parent}
    output = {}
    for method,field in [('primary','tpm'),('unscaled_TPM','tpm'),('estimated_counts','estimated_counts')]:
        factors = primary['summary'][method]['size_factors']
        curves = {g:guide_contrasts(row[field],factors) for g,row in records.items()}
        output[method] = {v:metrics(arms,{g:r[v] for g,r in curves.items()},panels) for v in
                          ('guide_balanced','NT1','NT2','NT1_rep1','NT1_rep2')}
    return dict(groups=panels,scores=output,freeze_sha256=sha256(FREEZE.read_bytes()).hexdigest(),
                external_score_sha256=sha256(SCORE.read_bytes()).hexdigest())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['freeze','score'])
    args=parser.parse_args()
    if args.action=='freeze':
        write(FREEZE,freeze())
    else:
        write(RESULTS/'rna_early_reliability_carrera.json.gz',score())
