"""Register historical Illumina probes and evaluate the maintained-EGF/withdrawal contrast."""
import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from score_broad_rna_transfer import aggregate
from score_flat90_transfer import HGNC_SHA, REG, ROOT, read_json, require, save, sha

SERIES = '5acaaa83626680937dd52ad347f5ee79d73c36406c26c6030d856f05bf720182'
ANNOTATION = '244c4ef6394abd8c87309318f3f27e9e63c45d2d1c3e89303818f1f63a290824'
ARMS = {
    'maintained': ['GSM645048', 'GSM645052', 'GSM645056'],
    'withdrawn': ['GSM645049', 'GSM645053', 'GSM645057'],
}
REGISTRATION = ROOT / 'results' / 'gse26264_probe_registration.json.gz'


def platform_rows(path):
    """Only the platform block is traversed. A SOFT family can also contain assay outcomes."""
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            if line.strip() == '!platform_table_begin':
                break
        for row in csv.DictReader(stream, delimiter='\t'):
            if row['ID'] == '!platform_table_end':
                return
            yield row
    raise ValueError('Unterminated GPL6947 table')


def concordant_probes(targets, platform, annotation):
    """Keep a 50-mer once if both datasets assign its sequence exclusively to the same gene."""
    platform = {r['ID']: r for r in platform}
    annotation = {r['ID']: r for r in annotation}
    require(platform.keys() == annotation.keys(), 'Different platform inventories')
    owners = defaultdict(set)
    candidates = defaultdict(list)
    symbols = {alias: g for g, ref in targets.items() for alias in ref.get('vendor_symbols', ref['symbols'])}
    for pid, old in platform.items():
        current = annotation[pid]
        seq = old['SEQUENCE'].upper()
        current_seq = current['Platform_SEQUENCE'].upper()
        ids = {s.strip() for s in current['Gene ID'].split('///') if s.strip()}
        owners[seq].update(s.strip() for s in old['Entrez_Gene_ID'].split('///') if s.strip())
        owners[current_seq].update(ids)
        gene = symbols.get(old['Symbol'])
        if gene and current['Gene symbol'] in targets[gene]['symbols'] and (
                ids == {targets[gene]['entrez']} == {old['Entrez_Gene_ID']} and
                seq == current_seq and len(seq) == 50 and set(seq) <= set('ACGT')):
            candidates[gene, seq].append(pid)
    return {g: sorted(min(pids) for (gene, seq), pids in candidates.items()
                      if gene == g and owners[seq] == {ref['entrez']}) for g, ref in targets.items()}


def register(folder):
    series, annotations, hgnc = (folder / 'series_family.soft.gz', folder / 'GPL6947.annot.gz',
                                  folder / 'hgnc_complete_set.txt')
    require([sha(p) for p in (series, annotations, hgnc)] == [SERIES, ANNOTATION, HGNC_SHA],
            'Unexpected input bytes')
    native = read_json(REG)['genes']
    with hgnc.open() as stream:
        approved = {row['symbol']: row for row in csv.DictReader(stream, delimiter='\t')
                    if row['status'] == 'Approved'}
    owners = defaultdict(set)
    for symbol, ref in approved.items():
        for alias in {symbol, *ref['alias_symbol'].split('|'), *ref['prev_symbol'].split('|')} - {''}:
            owners[alias].add(symbol)
    targets = {}
    for gene, info in native.items():
        if info['quarantine']:
            continue
        ref = approved[gene]
        require(ref['ensembl_gene_id'] == info['id'] and ref['hgnc_id'] == info['hgnc_id']
                and ref['entrez_id'].isdigit(), 'Native/HGNC identity changed ' + gene)
        targets[gene] = dict(ensembl=info['id'], hgnc=info['hgnc_id'], entrez=ref['entrez_id'],
                             symbols=info['accepted_symbols'], vendor_symbols=sorted(
                                 set(info['accepted_symbols']) | {
                                     alias for alias in ref['alias_symbol'].split('|')
                                     if alias and owners[alias] == {gene} and alias not in approved}))
    require(len(targets) == 89 and 'CDH1' not in targets, 'Expected 89 eligible target genes')
    selected = concordant_probes(targets, platform_rows(series), platform_rows(annotations))
    for gene in targets:
        targets[gene]['probes'] = selected[gene]
    return dict(genes=targets, excluded={'CDH1': native['CDH1']['quarantine']},
                native_registration_sha256=sha(REG), series_sha256=SERIES, annotation_sha256=ANNOTATION,
                hgnc_sha256=HGNC_SHA, samples=ARMS, denominator='24h EGF withdrawal',
                scale='submitted log2 transformed, quantile normalized')


def observed_contrast(arrays, probes, keep=(0, 1, 2)):
    differences = []
    for probe in probes:
        maintained, withdrawn = arrays[probe]
        require(len(maintained) == len(withdrawn) == 3, 'Expected triplicate measurements')
        differences.append(mean(maintained[i] - withdrawn[i] for i in keep))
    return median(differences)


def measure(path, probes):
    arrays = {}
    eligible = set(ARMS['maintained'] + ARMS['withdrawn'])
    labels, units = {}, {}
    table = False
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            line = line.rstrip('\r\n')
            if line.startswith('^SAMPLE = '):
                sample = line.split(' = ')[1]
            elif line.startswith('!Sample_title = '):
                labels[sample] = line.split(' = ')[1]
            elif line.startswith('#VALUE = '):
                units[sample] = line.split(' = ')[1]
            elif line == '!sample_table_begin':
                require(next(stream).strip() == 'ID_REF\tVALUE', 'Unexpected normalized sample header')
                table = sample in eligible
                if table:
                    require(sample not in arrays, 'Duplicate sample')
                    arrays[sample] = {}
            elif line == '!sample_table_end':
                table = False
            elif table:
                pid, value = line.split('\t')
                if pid in probes:
                    require(pid not in arrays[sample], 'Duplicate sample probe')
                    abundance = float(value)
                    require(math.isfinite(abundance), 'Nonfinite target signal')
                    arrays[sample][pid] = abundance
    require(set(arrays) == eligible, 'Missing sample block')
    for prefix, ids in (('MCF10A', ARMS['maintained']), ('MCF10A-EGF', ARMS['withdrawn'])):
        for n, accession in enumerate(ids, 1):
            require(labels[accession] == f'{prefix}_rep{n}' and
                    units[accession] == 'log2 transformed, quantile normalized', 'Arm or scale changed')
    covered = set.intersection(*(set(a) for a in arrays.values()))
    return {pid: tuple([arrays[s][pid] for s in ARMS[arm]] for arm in ('maintained', 'withdrawn'))
            for pid in covered}


def evaluation(folder, sealed_forecasts):
    registration = read_json(REGISTRATION)
    require(registration == register(folder), 'Blinded probe registration changed')
    genes = registration['genes']
    fits = {}
    hashes = {}
    training = {g: r['train_log2'] for g, r in read_json(REG)['genes'].items() if g in genes}
    for signature, filename in sealed_forecasts:
        path = Path(filename)
        require(sha(path) == signature, 'Precommitted withdrawal forecast checksum differs')
        document = read_json(path)
        profile = document['profile']
        require(profile not in hashes and document['study'] == 'GSE26264' and
                document['primary_preparation_hours'] == 96 and document['arm_hours'] == 24 and
                document['EGF_nM'] == 1.56 and document['insulin_nM'] == 860 and
                document['excluded'].keys() == {'CDH1'}, 'Forecast context or identity changed')
        require(all(document['development_log2'][g] == training[g] for g in genes),
                'Development-effect identity changed')
        for age in (48, 96):
            folds = document['preparations'][str(age)]['maintained_over_withdrawn_fold']
            require(set(folds) - {'CDH1'} == set(genes), 'Forecast coverage differs')
            fits[f'{profile}_{age}h'] = {g: math.log2(folds[g]) for g in genes}
        hashes[profile] = signature
    # Every model and the blinded assay identity must be registered before opening outcomes.
    require(set(hashes) == {'flat90', 'flat90-full', 'mixed-cycle', 'flat90-transient'},
            'Missing forecast arm')
    fits['half_training_effect'] = {g: value * .5 for g, value in training.items()}
    fits['full_training_effect'] = training
    fits['no_change'] = dict.fromkeys(genes, 0.)
    selected = {pid for ref in genes.values() for pid in ref['probes']}
    arrays = measure(folder / 'series_family.soft.gz', selected)
    details = {}
    subsets = defaultdict(dict)
    for gene, ref in genes.items():
        probes = [p for p in ref['probes'] if p in arrays]
        if not probes:
            details[gene] = dict(exclusion='No registered probe reported in all six samples')
            continue
        observed = observed_contrast(arrays, probes)
        variant = {'primary': observed}
        if len(probes) == 1:
            variant['single_probe'] = observed
        if len(probes) > 1:
            variant['multiple_probes'] = observed
        for n in range(3):
            variant[f'only_pair_{n+1}'] = observed_contrast(arrays, probes, keep=[n])
            variant[f'omit_pair_{n+1}'] = observed_contrast(arrays, probes,
                                                          keep=[j for j in range(3) if n != j])
        for group, value in variant.items():
            subsets[group][gene] = {arm: abs(pred[gene] - value) for arm, pred in fits.items()}
        details[gene] = dict(observed_log2=observed, probe_replicates={p: arrays[p] for p in probes},
                             predicted_log2={arm: pred[gene] for arm, pred in fits.items()},
                             primary_gain=abs(observed) - abs(fits['flat90_96h'][gene] - observed))
    return dict(study='GSE26264', primary_arm='flat90_96h', contrast='maintained over 24h withdrawn',
                registration_sha256=sha(REGISTRATION), forecasts_sha256=hashes,
                samples=ARMS, annotated_probes=len(selected), measured_probes=len(arrays),
                genes=details, summaries={group: aggregate(errors, sorted(errors))
                                          for group, errors in subsets.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_folder', type=Path)
    parser.add_argument('--forecast', nargs=2, action='append', metavar=('SEALED_SHA256', 'PATH'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.forecast:
        require(args.output is not None, 'Specify the score receipt output')
        save(args.output, evaluation(args.source_folder, args.forecast))
    else:
        save(REGISTRATION, register(args.source_folder))
