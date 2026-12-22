"""Score mature RNA under sequence-based exon probe definitions for the fixed sixteen targets."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

from foxo3_locus_assignment import FASTA_SHA, fasta_records
from foxo3_zeisel_probes import PGF_SHA, component_specificity, probe_design
from review_carrera_rna import RESULTS, SIGN_EPSILON, document
from zeisel_precursor import exon_curve, matrix_signals


WINDOWS = {'20_to_120_min':[1,2,3,4],'20_to_480_min':[1,2,3,4,5,6]}


def aligned_forecasts(genes,minutes):
    arms = {'constant':{g:[0.]*len(minutes) for g in genes}}
    identities = {}
    def load(name):
        path = RESULTS/(name+'.json.gz')
        identities[path.name] = sha256(path.read_bytes()).hexdigest()
        return document(path)
    prior = load('flat90_gse24391_refinement')
    release=document(RESULTS/'rna_kinetics_interface_verification.json')['model_xml_sha256']
    parent='39aa16848bd98ab8c1775fb9492ffba382188f65760bca3ace9d34a820b9d7c7'
    expected={'turnover':release['flat90-precursor'],'joint':release['flat90-synthesis'],
              'foxo3_suppression':release['flat90-foxo3'],'foxo3_clearance':release['flat90-foxo3-turnover'],
              'pol2':document(RESULTS/'pol2_transient_promoter_fit.json.gz')['candidate_sha256']}
    if prior['sbml_sha256']!=parent or prior['rna_minutes']!=minutes or prior['reference']!='own T0' or prior['deprivation_hours']!=48 or prior['bolus_nM']!=3.12:
        raise ValueError('Incorrect parent protocol')
    arms['parent'] = {g:[math.log2(x) for x in prior['models']['flat90_transient'][g]['rna_fold']] for g in genes}
    for arm,name in [('turnover','zeisel_sixteen_turnover_replay'),('joint','zeisel_sixteen_synthesis_replay'),
                     ('pol2','zeisel_sixteen_pol2_replay'),('foxo3_suppression','foxo3_suppression_earlier_clocks'),
                     ('foxo3_clearance','foxo3_turnover_earlier_clocks')]:
        stock=load(name)
        if stock['sbml_sha256']!=expected[arm] or stock['series'] not in ('GSE24391','GSE24391_GSE254479') or stock['reference']!='own T0' or stock['dose_nM']!=3.12 or stock['withdrawal_h']!=48 or max(stock['all_state_precision'].values())>1.:
            raise ValueError('Incorrect mature RNA replay')
        arms[arm]={g:[math.log2(stock['genes'][g]['mature_fold'][stock['minutes'].index(t)]) for t in minutes] for g in genes}
    return arms,identities


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('pgf',type=Path)
    cli.add_argument('reference',type=Path)
    cli.add_argument('matrix',type=Path)
    cli.add_argument('--target-strand',action='store_true',help='Check only sense-target transcript matches.')
    args=cli.parse_args()
    seal=document(RESULTS/'flat90_gupta_stock_freeze.json')
    registry=document(RESULTS/'flat90_external_registration.json.gz',seal['sha256_registry'])['genes']
    genes=seal['repeat_misses']
    exons=document(RESULTS/'zeisel_exon_replicates.json.gz')
    minutes=exons['minutes']
    fasta=args.reference/'canonical-transcripts.fa.gz'
    map_path=args.reference/'transcript-genes.tsv'
    index=document(args.reference/'index.json',seal['sha256_index_metadata'])
    if sha256(args.pgf.read_bytes()).hexdigest()!=PGF_SHA or sha256(fasta.read_bytes()).hexdigest()!=FASTA_SHA or sha256(map_path.read_bytes()).hexdigest()!=index['mapping_sha256']:
        raise ValueError('Changed probe or reference identity')
    body=args.matrix.read_bytes()
    if sha256(body).hexdigest()!=exons['matrix_sha256']:
        raise ValueError('Changed historical expression matrix')
    targets={probe:registry[g]['id'] for g in genes for probe in registry[g]['core_probes']}
    if len(targets)!=sum(len(registry[g]['core_probes']) for g in genes):
        raise ValueError('Overlapping previously registered probes')
    with gzip.open(args.pgf,'rt') as f:
        design=probe_design(f,targets)
    with map_path.open() as f:
        mapping=dict(csv.reader(f,delimiter='\t'))
    findings={}
    # Four loci at a time bound the peak size of the exact plus one-base pattern table.
    for i in range(0,len(genes),4):
        batch={p:design[p] for g in genes[i:i+4] for p in registry[g]['core_probes']}
        findings.update(component_specificity(batch,fasta_records(fasta),mapping,targets,25,both_strands=not args.target_strand))
    check=document(RESULTS/'foxo3_zeisel_probe_specificity.json.gz')
    if not args.target_strand and any(findings[k]!=v for k,v in check['probe_sets'].items()):
        raise ValueError('Independent single-gene FOXO3 audit differs')
    if targets['2920476'] not in findings['2920476']['components']['589237']['exact_loci']:
        raise ValueError('Registered sense-target orientation control failed')
    measured=matrix_signals(body,'GSE24391',set(targets))
    arms,identities=aligned_forecasts(genes,minutes)
    output=dict(study='GSE24391',minutes=minutes,reference='own T0',source_matrix_sha256=exons['matrix_sha256'],
                pgf_sha256=PGF_SHA,reference_fasta_sha256=FASTA_SHA,forecast_files_sha256=identities,groups=genes,
                probe_sets=findings,genes={},summary={})
    def sign(value):
        return 0 if abs(value)<=SIGN_EPSILON else math.copysign(1,value)
    for g in genes:
        sets=registry[g]['core_probes']
        original=exons['genes'][g]['exonic_log2']
        analyses={}
        output['genes'][g]=dict(id=registry[g]['id'],registered=len(sets),profiles=analyses)
        for rule in ['registered','exact_specific','one_substitution_specific']:
            kept={p:measured[p] for p in sets if p in measured and (rule=='registered' or findings[p][rule])}
            curves={r:exon_curve(kept,r,minutes) for r in ('ABC','A','B','C','AB','AC','BC')} if kept else {}
            if rule=='registered' and curves.get('ABC')!=original:
                raise ValueError('Original trajectory differs for '+g)
            analysis=dict(available_sets=sorted(kept),curves=curves,windows={})
            analyses[rule]=analysis
            if not kept:
                continue
            curve=curves['ABC']
            analysis['sign_reversals_vs_registered']=[t for t,a,b in zip(minutes[1:],original[1:],curve[1:]) if
                                                       a is not None and b is not None and sign(a)*sign(b)<0]
            for window,ix in WINDOWS.items():
                if any(curve[j] is None for j in ix):
                    continue
                analysis['windows'][window]={arm:mean(abs(forecasts[g][j]-curve[j]) for j in ix) for arm,forecasts in arms.items()}
    for rule in ('registered','exact_specific','one_substitution_specific'):
        output['summary'][rule]={}
        for window in WINDOWS:
            eligible={g:v['profiles'][rule]['windows'][window] for g,v in output['genes'].items() if window in v['profiles'][rule]['windows']}
            prior={g:v['profiles']['registered']['windows'][window] for g,v in output['genes'].items() if g in eligible}
            output['summary'][rule][window]=dict(eligible=sorted(eligible),missing=sorted(set(genes)-set(eligible)),arms={
                arm:dict(mean_gene_mae=mean(d[arm] for d in eligible.values()) if eligible else None,
                         genes_beating_constant=sorted(g for g,d in eligible.items() if d[arm]<d['constant']),
                         status_changed_vs_registered=sorted(g for g,d in eligible.items()
                            if (prior[g][arm]<prior[g]['constant'])!=(d[arm]<d['constant'])))
                for arm in arms})
    filename='zeisel_sixteen_specificity_score.json.gz'
    if args.target_strand:
        output['strand_sensitivity']='complement vendor pm:st, search each positive transcript sequence'
        filename='zeisel_sixteen_sense_target_score.json.gz'
    path=RESULTS/filename
    body=gzip.compress(json.dumps(output,sort_keys=True,allow_nan=False).encode(),mtime=0)
    if path.exists() and path.read_bytes()!=body:
        raise ValueError('A different sensitivity is already saved')
    path.write_bytes(body)


if __name__=='__main__':
    main()
