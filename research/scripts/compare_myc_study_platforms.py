"""Reconstruct matched Gross/McLean protein contrasts and MYC sequence-region sensitivity."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from math import isclose, isfinite, log2
from pathlib import Path
import re
from statistics import mean, median

from audit_myc_protein_per_rna_panel import reference_antibodies
from score_dusp6_gse282654 import SAMPLES

ROOT = Path(__file__).resolve().parents[1]
# Gross labels for three treatments omit the EGF co-ligand in the deposited matrix.
GROSS_CONDITIONS = {'EGF':'EGF','HGF':'HGF','OSM':'OSM','PBS':'PBS',
                    'EGF_TGFB':'TGFB','EGF_BMP2':'BMP2','EGF_IFNG':'IFNG'}
TMT_CONDITIONS = {'EGF':'egf','OSM':'osm','TGFB':'tgf','PBS':'pbs','EGF_TGFB':'egf_tgf','EGF_OSM':'egf_osm'}
COMMON = ('EGF','OSM','EGF_TGFB','PBS')
CYCLE = ('MKI67', 'PCNA', 'MCM2', 'MCM3', 'MCM4', 'MCM5', 'MCM6', 'MCM7',
         'CCNA2', 'CCNB1', 'CDK1', 'CDC20')


def arm_contrast(abundance, ligand):
    # Both inputs are log2 abundances. Within-arm temporal change can include scale drift.
    folds = {ligand+'_over_PBS_'+str(t)+'h': 2**(abundance[f'{ligand}_{t}']-abundance[f'PBS_{t}'])
             for t in (1, 24)}
    for arm in (ligand, 'PBS'):
        folds[arm+'_24_over_1'] = 2**(abundance[f'{arm}_24']-abundance[f'{arm}_1'])
    return folds


def common_summary(pairs):
    from scipy.stats import spearmanr, theilslopes
    # First coordinate is TMT, second is RPPA. Fit on other proteins exclusively.
    xs, ys = zip(*(p for gene, p in sorted(pairs.items()) if gene != 'MYC'))
    target_x, target_y = pairs['MYC']
    slope, intercept, _, _ = theilslopes(ys, xs)
    discrepancy = target_y-target_x
    return dict(reference_n=len(xs), TMT_reference_median_fold=2**median(xs),
                RPPA_reference_median_fold=2**median(ys), MYC_TMT_fold=2**target_x,
                MYC_RPPA_fold=2**target_y,
                MYC_discrepancy_after_panel_center_fold=2**(discrepancy-median(ys)+median(xs)),
                reference_fraction_with_discrepancy_at_or_below_MYC=mean(y-x <= discrepancy for x,y in zip(xs,ys)),
                TMT_target_percentile=100*mean(x <= target_x for x in xs),
                RPPA_target_percentile=100*mean(y <= target_y for y in ys),
                rank_correlation=float(spearmanr(xs,ys).statistic),
                robust_slope=float(slope), RPPA_predicted_MYC_fold=2**float(intercept+slope*target_x))


def region_summary(intervals):
    # Shared sequence creates dependence across missed-cleavage variants.
    regions = []
    for start, end, log_fold in sorted(intervals):
        if start >= end or not isfinite(log_fold):
            raise ValueError('Invalid peptide interval or log fold')
        if not regions or start >= regions[-1][1]:
            regions.append([start, end, []])
        regions[-1][1] = max(regions[-1][1], end)
        regions[-1][2].append(log_fold)
    if not regions:
        raise ValueError('No valid MYC sequence regions')
    centers = [median(values) for _,_,values in regions]
    omitted = [2**median(centers[:i]+centers[i+1:]) for i in range(len(centers))] if len(centers)>1 else []
    return dict(region_count=len(regions), region_equal_weight_fold=2**median(centers),
                one_region_omitted_fold_range=[min(omitted),max(omitted)] if omitted else None,
                regions=[dict(start=a,end_exclusive=b,peptides=len(v),median_fold=2**median(v)) for a,b,v in regions])


def conditional_forecast(target, early, late, vehicle_drift, single_ligands=('EGF','OSM','TGFB')):
    references = sorted(set(single_ligands) - set(target.split('_')))
    # Sharing the vehicle changes the estimand from raw temporal drift to drift
    # relative to a simultaneous control. Exclude components for combinations.
    trend = median(late[gene]-early[gene] for gene in references)
    predicted = dict(constant=0., early_persistence=early[target],
                     vehicle_corrected=early[target]-vehicle_drift,
                     reference_time_change=early[target]+trend)
    return dict(references=references,observed_24h_fold=2**late[target],
                predicted_log2=predicted,absolute_error_log2={k:abs(x-late[target]) for k,x in predicted.items()})


def forecast_panel(tmt, rppa):
    panels = {}
    for name,row,keys,extra in [('TMT',tmt,TMT_CONDITIONS,['EGF_TGFB','EGF_OSM']),
                               ('RPPA',rppa,GROSS_CONDITIONS,['EGF_BMP2','HGF','EGF_IFNG'])]:
        singles = [k for k in keys if k!='PBS' and '_' not in k]
        def abundance(key,hour):
            col = f'{keys[key]}_{hour}' + ('hr' if name=='TMT' else '')
            quantity = float(row[col])
            return log2(quantity) if name=='TMT' else quantity
        contrasts = [{k:abundance(k,t)-abundance('PBS',t) for k in keys if k!='PBS'} for t in (1,24)]
        per_ligand = {k:conditional_forecast(k,*contrasts,abundance('PBS',24)-abundance('PBS',1),singles)
                      for k in contrasts[0]}
        panels[name] = dict(ligands=per_ligand,additional_arms=list(extra),
                            additional_arm_MAE_log2={method:mean(per_ligand[arm]['absolute_error_log2'][method]
                            for arm in extra) for method in per_ligand['EGF']['predicted_log2']})
    return panels


def rows(path):
    opener = gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',newline='') as stream:
        yield from csv.DictReader(stream,delimiter='\t' if path.suffix=='.tsv' else ',')


def analyze(source):
    specimens = (ROOT/'results/gross_rppa_treatment_composition.json').read_bytes()
    composition_sha = hashlib.sha256(specimens).hexdigest()
    if composition_sha!='d6ad60b799313d7f6c39f260f142cf9d4f3d003be546fe1ed277d5b8050d650c':
        raise ValueError('Gross specimen composition changed')
    conditions = json.loads(specimens)['conditions']
    for condition,label in GROSS_CONDITIONS.items():
        row = conditions[label]['metadata']
        if (row['second_ligand']=='EGF') != condition.startswith('EGF_'):
            raise ValueError('Gross short label disagrees with co-ligand metadata')
    prior = json.loads((ROOT/'results/myc_mclean_tmt_24h.json').read_bytes())
    rna = json.loads((ROOT/'results/gse282654_dusp6_score.json').read_bytes())
    with gzip.open(ROOT/'results/myc_protein_per_rna_reference_panel.json.gz') as stream:
        gross = json.load(stream)
    paths = {}
    hashes = {}
    files = [('gene','abundance_gene_None.tsv',prior['files']['gene']['sha256']),
             ('peptides','abundance_peptide_None.tsv',prior['files']['peptides']['sha256']),
             ('channel','experiment_annotation.tsv',prior['files']['channel']['sha256']),
             ('rppa','MDD_RPPA_Level4.csv',gross['matrix_sha256']),
             ('antibodies','MDD_RPPA_antibodyAnnotations.csv',gross['annotation_sha256']),
             ('rna','GSE282654_MDD_ligandCombination_RNAseq_counts_allGene.csv.gz',rna['input_compressed_sha256'])]
    for key,name,expected in files:
        path, = source.rglob(name)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError('Changed source '+name)
        paths[key],hashes[name] = path,digest
    channels = [r for r in rows(paths['channel']) if r['sample_name'] in TMT_CONDITIONS.values()]
    if Counter((r['sample'],r['replicate']) for r in channels) != Counter(
            (f'{ligand}_{t}hr','1') for ligand in TMT_CONDITIONS.values() for t in (1,24)):
        raise ValueError('Unexpected TMT treatment channels')
    antibodies = reference_antibodies(rows(paths['antibodies']))
    matrix = {r['antibody']:r for r in rows(paths['rppa'])}
    groups = defaultdict(list)
    for r in rows(paths['gene']):
        if r['Index'] in antibodies:
            groups[r['Index']].append(r)
    measurements = {}
    counts = {}
    accessions = {}
    for gene,group in groups.items():
        if len(group)!=1 or antibodies[gene] not in matrix:
            continue
        g = group[0]
        if not re.fullmatch(r'[A-Z0-9]{6,10}(?:-\d+)?',g['ProteinID']):
            continue
        protein = matrix[antibodies[gene]]
        try:
            tmt = {f'{name}_{t}':log2(float(g[f'{TMT_CONDITIONS[name]}_{t}hr'])) for name in COMMON for t in (1,24)}
            rppa = {f'{name}_{t}':float(protein[f'{GROSS_CONDITIONS[name]}_{t}']) for name in COMMON for t in (1,24)}
        except ValueError:
            continue
        if all(isfinite(x) for a in [tmt,rppa] for x in a.values()):
            measurements[gene] = tmt,rppa
            counts[gene] = int(g['NumberPSM'])
            accessions[gene] = g['ProteinID']
    if accessions.get('MYC')!='P01106':
        raise ValueError('MYC total-protein mapping changed')
    def contrasts(gene,ligand,time):
        return tuple(a[f'{ligand}_{time}']-a[f'PBS_{time}'] for a in measurements[gene])
    panels = {}
    arms = {}
    for ligand in COMMON[:-1]:
        arms[ligand] = dict(zip(('TMT','RPPA'),[arm_contrast(a,ligand) for a in measurements['MYC']]))
        for time in (1,24):
            for minimum in (1,3):
                pairs = {g:contrasts(g,ligand,time) for g in measurements if counts[g]>=minimum}
                panels[f'{ligand}_{time}h_minPSM{minimum}'] = common_summary(pairs)
    gross_genes = gross['cohorts']['primary_24h']['genes']
    development_rna = defaultdict(list)
    for row in rows(paths['rna']):
        symbol = row['hgnc_symbol']
        if symbol in measurements and symbol in gross_genes:
            limbs = [[float(row[s['column']])/rna['size_factors'][s['column']] for s in SAMPLES if s['group']==arm]
                     for arm in ('EGF','PBS')]
            arm_means = [mean(values) for values in limbs]
            development_rna[symbol].append(log2(arm_means[0]/arm_means[1]) if min(arm_means)>0 else None)
    residuals = {}
    for gene,values in development_rna.items():
        if len(values)==1 and values[0] is not None:
            tmt,rppa = contrasts(gene,'EGF',24)
            if not isclose(rppa,gross_genes[gene]['protein_log2'],abs_tol=1e-12):
                raise ValueError('Gross reference antibody changed: '+gene)
            residuals[gene] = tmt-values[0], rppa-log2(gross_genes[gene]['rna_fold'])
    residual_panels = {str(threshold):common_summary({g:v for g,v in residuals.items()
                       if gross_genes[g]['min_mean_tpm']>=threshold}) for threshold in (1,10)}
    peptides = []
    for r in rows(paths['peptides']):
        if r['Gene']!='MYC' or r['ProteinID']!='P01106':
            continue
        p,e = float(r['pbs_24hr']),float(r['egf_24hr'])
        start,end = int(r['Start']),int(r['End'])
        if end-start!=len(r['Peptide']):
            raise ValueError('Peptide position convention changed')
        empty = [float(v) for k,v in r.items() if k.startswith('empty_') and v not in ('NA','')]
        peptides.append(dict(sequence=r['Peptide'],start=start,end=end,fold=e/p,
                             prob=float(r['MaxPepProb']),PBS=p,EGF=e,
                             measured_empty_channels=len(empty),median_empty=median(empty) if empty else None))
    expected = {r['sequence']:r['egf_over_pbs'] for r in prior['peptides']}
    if len(peptides)!=len(expected) or any(not isclose(r['fold'],expected[r['sequence']]) for r in peptides):
        raise ValueError('MYC peptide quantities or identities changed')
    regions = {str(q):region_summary([(r['start'],r['end'],log2(r['fold'])) for r in peptides if r['prob']>=q])
               for q in (0,0.99)}
    markers = {g:dict(zip(('TMT','RPPA'),[2**x for x in contrasts(g,'EGF',24)])) for g in CYCLE if g in measurements}
    return dict(source_sha256=hashes,plans='docs/MYC_CROSS_STUDY_DIAGNOSTIC_PLAN.md',MYC_arms=arms,
                source_condition_labels=dict(RPPA=GROSS_CONDITIONS,TMT=TMT_CONDITIONS),
                gross_composition_sha256=composition_sha,
                Gross_combination_EGF_ng_per_ml=dict(specimen_metadata=20,paper_methods=10),
                other_protein_panels=panels,matched_24h_protein_per_RNA=residual_panels,
                conditional_forecasts=forecast_panel(groups['MYC'][0],matrix[antibodies['MYC']]),
                shared_antibodies={g:dict(antibody=antibodies[g],accession=accessions[g],PSMs=counts[g])
                                   for g in sorted(measurements)},cell_cycle_markers=markers,
                peptide_regions=regions,peptides=peptides,
                MYC_peptide_intensity_sum_fold=sum(p['EGF'] for p in peptides)/sum(p['PBS'] for p in peptides))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_root',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.source_root),indent=2,sort_keys=True,allow_nan=False)+'\n')
