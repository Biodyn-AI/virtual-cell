"""Test a fixed abundance-driven clearance explanation with the original matched cellular proteomics assays."""
import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

from compare_myc_study_platforms import rows
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha

CLEARANCE=('FBXW7','SKP2','CAPN1','CAPN2')
PANEL=('MYC',*CLEARANCE,'CAPNS1','CAST','PIN1','GSK3A','GSK3B','PPP2R5A','USP28','CUL1','SKP1','EIF4E','EIF4EBP1','RPS6KB1','MTOR')
ANTIBODIES=('c-Myc','4E-BP1','4E-BP1_pS65','eIF4E','eIF4E_pS209','GSK-3a-b','GSK-3a-b_pS21_S9',
            'mTOR','mTOR_pS2448','p70-S6K1','p70-S6K_pT389')
TIME=RESULTS/'myc_timing_bound_v24_pooled.json.gz'
PRIOR=RESULTS/'myc_cross_study_platforms.json'
PLAN=ROOT/'docs/MYC_REGULATOR_ABUNDANCE_PLAN.md'


def clearance_range(folds,rna,protein):
    require(all(isfinite(v) and v>0 for v in (*folds.values(),rna,protein)),'Positive molecular fold required')
    bounds=min([1.,*folds.values()]),max([1.,*folds.values()]);required=rna/protein
    return dict(range=list(bounds),required_fold=required,attainable=bounds[0]<=required<=bounds[1],included=sorted(folds),
                maximum_translation_per_RNA_fold_at_observed_protein=protein*bounds[1]/rna)


def tmt_folds(row):
    pairs={str(h):[float(row[f'{k}_{h}hr']) for k in ('egf','pbs')] for h in (1,24)}
    require(all(isfinite(x) and x>0 for pair in pairs.values() for x in pair),'Incomplete TMT measurements')
    return {h:treated/control for h,(treated,control) in pairs.items()}


def review(source):
    pins=read_json(PRIOR)['source_sha256'];files={}
    for name in ('abundance_gene_None.tsv','abundance_peptide_None.tsv','MDD_RPPA_Level4.csv','MDD_RPPA_antibodyAnnotations.csv'):
        matches=list(source.rglob(name));require(len(matches)==1 and sha(matches[0])==pins[name],'Changed or ambiguous source '+name)
        files[name]=matches[0]
    proteins=defaultdict(list);support=defaultdict(list)
    for r in rows(files['abundance_gene_None.tsv']):
        if r['Index'] in PANEL:
            proteins[r['Index']].append(r)
    for r in rows(files['abundance_peptide_None.tsv']):
        if r['Gene'] in PANEL:
            support[r['Gene']].append(r)
    tmt={}
    for g in PANEL:
        r=proteins[g];ps=support[g]
        if len(r)!=1:
            tmt[g]=dict(gene_rows=len(r),eligible=False);continue
        row=r[0];peptides=defaultdict(list)
        for p in ps:
            peptides[p['Peptide']].append(tmt_folds(p))
        each={k:{h:median(v[h] for v in forms) for h in ('1','24')} for k,forms in peptides.items()}
        tmt[g]=dict(gene_rows=1,protein_id=row['ProteinID'],PSMs=int(float(row['NumberPSM'])),distinct_peptides=len(each),
                    eligible=len(each)>=2,fold=tmt_folds(row),peptide_folds=each,
                    median_peptide_fold={h:median(v[h] for v in each.values()) for h in ('1','24')} if each else {})
    annotations={r['MDD_style'].replace('\\_','_'):r for r in rows(files['MDD_RPPA_antibodyAnnotations.csv'])}
    gross={}
    for r in rows(files['MDD_RPPA_Level4.csv']):
        label=r['antibody']
        if label in ANTIBODIES:
            require(label not in gross and label in annotations,'Unmapped or repeated Gross reagent')
            info=annotations[label]
            gross[label]=dict(symbols=info['Symbols'].split(),sites=info['Sites'],reagent=info['MDD'],
                              fold={str(h):2**(float(r[f'EGF_{h}'])-float(r[f'PBS_{h}'])) for h in (1,24)})
    require(set(gross)==set(ANTIBODIES) and tmt['MYC']['eligible'],'Missing parental-cell calibration')
    source_rna=read_json(TIME);rna=source_rna['observations']['encoding_all_nine_peptides']['fold']
    protein=tmt['MYC']['fold']['24'];require(abs(protein-source_rna['protein_fold'])<.001,'Different MYC reporter')
    included=[g for g in CLEARANCE if tmt[g]['eligible']]
    bounds={key:clearance_range({g:tmt[g][key]['24'] for g in included},rna,protein) for key in ('fold','median_peptide_fold')}
    return dict(TMT=tmt,Gross_RPPA=gross,clearance_bounds=bounds,missing_clearance_adaptors=sorted(set(CLEARANCE)-set(included)),
                source_sha256={p.name:sha(p) for p in (*files.values(),TIME,PRIOR,PLAN,Path(__file__))},
                assay_limits='The four registered clearance components may differ in activity, substrate specificity, localization and inhibition; one TMT pair per time')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('source',type=Path);args=cli.parse_args()
    save(RESULTS/'myc_regulator_abundance_constraints.json.gz',review(args.source))
