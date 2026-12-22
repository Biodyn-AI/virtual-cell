"""Forecast downstream RNA during sustained CDK4/6 inhibition from external donor cultures."""
import argparse
import csv
import gzip
import re
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

from fit_palbo_rna_synthesis import serial_fraction
from hms48_source import digest
from lineage_clock import load, save
from score_flat90_transfer import read_json
from score_tgfb_smad_rna import normalize_counts

SOURCE_HASH = {
    'GSE145316_RAW.tar': '609ac3962a4fdc52c8d3e080d17775d2763858dc82b1812350747d45b5ac48c5',
    'GSE145316_family.soft.gz': 'ff4a9c668d3f03afbc6a914dbe323d717f51cf4bde85abba92d2ca9d572bf547',
    'GSE341330_dedup_countTable_geneName.tsv.gz': 'ecc81bf494ab3ea838312cb84503b318aa990ee5673f6e3a440c756b058b6086',
    'GSE341330_family.soft.gz': '39b08efd7cbad975d0ec8c4efc40f2859c353ae0cfe430655a16f51220f89a80',
    'GSE255765_NGS3666_CountMatrix.txt.gz': '474bbb92d6e1ff58865f83692787bf590da01b996e320c3c9d3a645ef2bb5208',
    'GSE255765_family.soft.gz': '07d7e0006f105394d70f2e2625296fcccc9e00dce0272fffa81111aaba311c5d',
    'GSE99116_RPKM_acute.csv.gz': 'bedb4ada92b32740e6403c13ed8d21841f5f5f6a3afe4eba26d7eb1ee9add70f',
    'GSE99116_family.soft.gz': '20083859df5bb2b44c81b5a6cc3e27b3c5fc83c8b5ba9455ce45d43e7f1b6b90',
}
REFERENCE_HASH = {
    'rb_rebound_frozen.json.gz':'00319b3dfd20b1ddb6953cd942809ee8e031de71d4f534e20a7031a75952a160',
    'rb_response_frozen.json.gz':'c257e50f9c4166183fa1271cf8ab3eaef2fc3258e1fa812a0d24382d9a47cb66',
    'palbociclib_gene_synthesis_fit.json.gz':'b911d62914c7acc696d1d50c0b81fad668b06ab18848b0b0c978e81ad94de9c1',
    'flat90_gupta_stock_freeze.json':'28f3c3df4d156a926ad97b55a3746138762d4b7203694bd9382969a9c7badb11',
}
DOSES = (0.25, 0.5)


def checked(folder, name, hashes=SOURCE_HASH):
    path = folder / name
    if digest(path) != hashes[name]:
        raise ValueError(f"Unrecognized input {path}")
    return path


def soft_samples(raw, series, hashes=SOURCE_HASH):
    with gzip.open(checked(raw, series + '_family.soft.gz', hashes), 'rt') as stream:
        blocks = stream.read().split('^SAMPLE = ')[1:]
    samples = []
    for block in blocks:
        fields = {'accession': block.splitlines()[0]}
        for key, value in re.findall(r'^!Sample_(title|description|characteristics_ch1) = (.*)$', block, re.M):
            if key == 'characteristics_ch1':
                key, value = value.split(': ', 1)
            fields[key] = value.strip()
        samples.append(fields)
    return samples


def matrix(raw, filename, sample_ids, hashes=SOURCE_HASH):
    with gzip.open(checked(raw, filename, hashes), 'rt') as stream:
        records = csv.reader(stream, delimiter='\t')
        header = next(records)
        indices = [header.index(s) for s in sample_ids]
        genes, rows = [], []
        for row in records:
            genes.append(row[0])
            rows.append([float(row[i]) for i in indices])
    return genes, np.asarray(rows)


def cohort_contrast(genes, counts, n_controls, method):
    """Give each biological library equal weight, retaining only uniquely identified genes."""
    norm, factors = normalize_counts(counts, method)
    ctrl, treated = norm[:, :n_controls].mean(axis=1), norm[:, n_controls:].mean(axis=1)
    eligible = (counts[:, :n_controls].mean(axis=1) >= 10) & (counts[:, n_controls:].mean(axis=1) >= 10)
    occurrences = Counter(genes)
    return ({g:float(v) for g,v,keep in zip(genes,np.log2((treated+.5)/(ctrl+.5)),eligible)
             if keep and occurrences[g]==1}, factors.tolist())


def time_donor(raw):
    samples = soft_samples(raw,'GSE255765')
    curves = {}
    for hour in (24,96):
        ids = [s['title'].split('_')[-1] for drug in ('DMSO','Palbociclib') for s in samples
               if s['cell line']=='MCF-7' and s['treatment']==f'{drug}_{hour}h']
        if len(ids) != 4:
            raise ValueError('Expected donor duplicates per arm')
        genes, counts = matrix(raw,'GSE255765_NGS3666_CountMatrix.txt.gz',ids)
        curves[hour] = cohort_contrast(genes,counts,2,'median_ratio')[0]
    return curves


def early_donor(raw):
    samples = soft_samples(raw,'GSE99116')
    selected = [s for s in samples if s['cell line']=='MCF7' and s['time']=='24 hr']
    expected = [s['title'] for drug,dose in [('Control','0 uM'),('Palbociclib','0.3 uM')]
                for s in selected if s['agent']==drug and s['dose']==dose]
    if sorted(expected) != ['MCF7_Control_0_24_rep1','MCF7_Control_0_24_rep2','MCF7_Palbociclib_0.3_24']:
        raise ValueError(f'Unexpected dose donor {expected}')
    contrasts = {}
    with gzip.open(checked(raw,'GSE99116_RPKM_acute.csv.gz'),'rt') as stream:
        table = csv.reader(stream)
        header = next(table)
        inds = [header.index(s) for s in expected]
        for row in table:
            vehicle = (float(row[inds[0]]) + float(row[inds[1]]))/2
            treated = float(row[inds[2]])
            if min(vehicle,treated) >= 1:
                if row[0] in contrasts:
                    raise ValueError('Duplicate RPKM feature')
                contrasts[row[0]] = float(np.log2((treated+.1)/(vehicle+.1)))
    return contrasts


def response_kernel(hours, half_life, residual):
    # The response to two consecutive constant inputs is the sum of two shifted step responses.
    return (serial_fraction(hours, half_life)
            - (1.-residual)*serial_fraction(max(0., hours-24.), half_life))


def calibrated_fold(donor_log, half_life, hours, residual, exposure_ratio):
    early = serial_fraction(24., half_life)
    donor_factor = np.clip(1. + np.expm1(np.log(2.)*donor_log)/early, 1/16, 16.)
    # Bound the target production rate too, including when its dose exceeds the donor dose.
    amplitude = np.clip((donor_factor-1.)*exposure_ratio, 1/16-1., 15.)
    return float(np.log2(1. + amplitude*response_kernel(hours,half_life,residual)))


def freeze(raw, refs):
    reg = {k:read_json(checked(refs,k,REFERENCE_HASH)) for k in REFERENCE_HASH}
    ids = {**reg['flat90_gupta_stock_freeze.json']['target_ids'],'MYC':'ENSG00000136997'}
    fit = reg['palbociclib_gene_synthesis_fit.json.gz']['genes']
    if set(ids)!=set(fit) or len(set(ids.values()))!=90:
        raise ValueError('Mismatch in registered RNA identities')
    rb = reg['rb_rebound_frozen.json.gz']['mcf7']['Palbociclib_G1']
    deficit = [np.maximum(0.,1-np.asarray(rb[t])/rb[ctrl]) for t,ctrl in [('early','control24'),('late','control48')]]
    dose_curves = reg['rb_response_frozen.json.gz']['all_doses']['forecasts']['24']
    grid = sorted(float(d) for d in dose_curves)
    hafner, genentech = early_donor(raw), time_donor(raw)
    forecasts = {}
    for dose in DOSES:
        d24,d48 = [np.interp(np.log(dose), np.log(rb['doses']), x) for x in deficit]
        residual = float(np.clip(d48/d24, 0., 1.)) if d24>0 else 1.
        scales = {'flat':1.}
        for method in ('native_scale','occupancy','hill'):
            loss = [1.-2.**dose_curves[str(d)][method] for d in grid]
            at_dose,at_donor = np.interp(np.log([dose,.3]),np.log(grid),loss)
            scales[method] = float(at_dose/at_donor)
        genes = {}
        for g,ens in ids.items():
            r = fit[g]
            half = r['half_minutes']/60.
            a,b,c = hafner.get(ens,0.), genentech[24].get(ens,0.), genentech[96].get(ens,0.)
            parent = float(np.log2(1+(r['shrunk']-1.)*min(dose,1.)*serial_fraction(48,half)))
            forecasts_g = {'constant':0., 'mcf10a_parent':parent, 'hafner_24':a, 'hafner_24_half':a/2,
                'genentech_24':b, 'genentech_96':c, 'genentech_interpolation':(2*b+c)/3,
                'independent_donors_24':(a+b)/2, 'independent_donors_interpolated':(a+(2*b+c)/3)/2,
                'hafner_parent':(a+parent)/2, 'genentech_parent':(b+parent)/2}
            for key, scale in scales.items():
                for sched, drive in [('sustained',1.),('fixed_half',.5),('rb_recovery',residual),
                                     ('half_rb_recovery',(1+residual)/2)]:
                    forecasts_g[f'{key}_{sched}'] = calibrated_fold(a,half,48,drive,scale)
            forecasts_g['flat_sustained_shrunk'] = forecasts_g['flat_sustained']/2
            genes[g] = {'forecast':forecasts_g,'donors_available':[ens in hafner,ens in genentech[24],ens in genentech[96]]}
        forecasts[str(dose)] = dict(residual_drive=residual, exposure_ratio=scales, genes=genes)
    return dict(forecasts=forecasts, donor_sources={k:v for k,v in SOURCE_HASH.items()
                if k.startswith(('GSE99116','GSE255765'))},reference_sha256=REFERENCE_HASH)


def recipients(raw):
    samples = soft_samples(raw,'GSE341330')
    caldon = [s['description'].removeprefix('Library name: ') for arm in ['MCF7_vehicle','MCF7_48h_palbociclib']
              for s in samples if s['title'].startswith(arm+'_rep')]
    if len(caldon)!=6 or len(set(caldon))!=6:
        raise ValueError('Expected three vehicle and three acute libraries')
    yield 'GSE341330_WT', .5, 3, matrix(raw, 'GSE341330_dedup_countTable_geneName.tsv.gz', caldon)
    samples = soft_samples(raw,'GSE145316')
    with tarfile.open(checked(raw,'GSE145316_RAW.tar')) as source:
        for name,genotype in [('WT','wild type'),('KO','RB Knockout')]:
            arms = [s for drug in ('DMSO','Palbociclib') for s in samples if s['genotype']==genotype and s['agent']==drug]
            if len(arms)!=4:
                raise ValueError('Expected duplicate RB assay libraries')
            features, cols = [], []
            for s in arms:
                filename = f"{s['accession']}_{s['title']}.counts.txt.gz"
                with source.extractfile(filename) as member, gzip.open(member,'rt') as stream:
                    records = csv.reader(stream,delimiter='\t')
                    next(records)
                    genes, values = zip(*((g,float(x)) for g,x in records))
                if features and genes!=features:
                    raise ValueError('Gene order differs across count files')
                features = genes
                cols.append(values)
            yield f'GSE145316_{name}', .25, 2, (features,np.asarray(cols).T)


def summary(rows):
    methods = next(iter(rows.values()))['forecast']
    output = {}
    for m in methods:
        delta = np.array([abs(v['forecast'][m]-v['observed'])-abs(v['observed']) for v in rows.values()])
        output[m] = dict(mae=float(np.mean([abs(v['forecast'][m]-v['observed']) for v in rows.values()])),
                         wins=int(sum(delta < -1e-10)), ties=int(sum(abs(delta)<=1e-10)), losses=int(sum(delta > 1e-10)))
    return output


def score(raw, frozen):
    panels = {}
    for name,dose,n,(features,counts) in recipients(raw):
        by_method = {}
        for normalization in ('median_ratio','CPM'):
            measured, factors = cohort_contrast(features,counts,n,normalization)
            panel = frozen['forecasts'][str(dose)]['genes']
            rows = {}
            for gene,v in panel.items():
                if gene in measured:
                    pred = v['forecast'].copy()
                    if name.endswith('_KO'):
                        pred.update({m+'_half_residual':x/2 for m,x in v['forecast'].items()})
                    rows[gene] = dict(observed=measured[gene],forecast=pred)
            by_method[normalization] = dict(n=len(rows),excluded=sorted(set(panel)-set(rows)),factors=factors,
                                            scores=summary(rows),genes=rows)
        panels[name] = by_method
    interaction = {}
    for norm in ('median_ratio','CPM'):
        wt,ko = [panels['GSE145316_'+g][norm]['genes'] for g in ('WT','KO')]
        rows = {g:dict(observed=v['observed']-ko[g]['observed'], forecast=v['forecast'])
                for g,v in wt.items() if g in ko}
        interaction[norm] = dict(n=len(rows),genes=rows,scores=summary(rows))
    return dict(panels=panels,genotype_interaction=interaction)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','score'))
    for key in ('raw','reference_or_freeze','out'):
        cli.add_argument(key,type=Path)
    args=cli.parse_args()
    if args.stage=='freeze':
        document=freeze(args.raw,args.reference_or_freeze)
    else:
        document=score(args.raw,load(args.reference_or_freeze))
        document['forecast_sha256']=digest(args.reference_or_freeze)
        document['target_sources']={k:v for k,v in SOURCE_HASH.items() if k.startswith(('GSE145316','GSE341330'))}
    save(args.out,document)
