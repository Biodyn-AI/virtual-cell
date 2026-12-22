"""Score frozen RNA recovery forecasts on MCF10A and the independent Granada MCF7 cultures."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from cross_line_withdrawal import read, save, hash_file
from withdrawal_persistence import predictions, nearest_transfer

ROOT = Path(__file__).resolve().parents[1]
COUNT = 'GSE247138_raw_counts_GRCh38.p13_NCBI.tsv.gz'
MATRIX = 'GSE247138_series_matrix.txt.gz'
PINS = {COUNT: 'cbd03fa5a946b168c12560113b3000887e5a6cd4c65e011247062b760383f323',
        MATRIX: '558e18b0bdb614d5db645fe8cd3cc08fe96e3479caa7ef644270ded4e6faacf8'}


def mcf10a(source, memory, native_genes):
    experiments = {'Jain': source['primary']['Jain']['measured_start']['records'],
                   'Johnson': source['sensitivity']['Johnson_available_seed']['measured_start']['records']}
    output = {}
    for receiver, target in experiments.items():
        donor = next(value for name, value in experiments.items() if name != receiver)
        donors = {int(on): {int(off): {g: row['observed'] for g, row in genes.items()}
                            for off, genes in clocks.items()} for on, clocks in donor.items()}
        anchors = defaultdict(list)
        for clocks in donor.values():
            genes = next(iter(clocks.values()))
            for gene, row in genes.items():
                anchors[gene].append(row['persistence'])
        clocks_mae, sizes = {}, {}
        for on, clocks in target.items():
            for off, records in clocks.items():
                clock = f'{on}on_{off}off'
                matched = sorted(records.keys() & anchors.keys())
                for panel, genes in (('all', matched), ('native', [g for g in matched if g in native_genes])):
                    if not genes:
                        continue
                    sizes.setdefault(panel, {})[clock] = len(genes)
                    errors = defaultdict(list)
                    for g in genes:
                        obs, measured = records[g]['observed'], records[g]['persistence']
                        start = median(anchors[g])
                        rho = memory['by_gene'].get(g, memory['shared'])
                        direct = nearest_transfer(donors, g, int(on), int(off))
                        for label, seed in (('donor',start), ('half_donor',start/2), ('measured',measured)):
                            methods = predictions(seed, int(off), memory['shared'], rho, int(on))
                            if label != 'measured':
                                methods['nearest_donor'] = direct / (2 if label == 'half_donor' else 1)
                            for method, forecast in methods.items():
                                errors[(label,method)].append(abs(obs-forecast))
                    for (label, method), err in errors.items():
                        clocks_mae.setdefault(panel,{}).setdefault(label,{}).setdefault(method,{})[clock] = mean(err)
        aggregated = {panel: {name: {method: mean(v.values()) for method,v in methods.items()}
                              for name,methods in sets.items()} for panel,sets in clocks_mae.items()}
        output[receiver] = dict(panel_counts=sizes, clock_mae=clocks_mae, mae=aggregated)
    return output


def granada_counts(directory, annotation):
    for name, digest in PINS.items():
        if hash_file(directory/name) != digest:
            raise ValueError(f'Changed Granada input {name}')
    with gzip.open(directory/MATRIX, 'rt') as stream:
        meta = {r[0]: r[1:] for r in csv.reader(stream,delimiter='\t') if r and
                r[0] in ('!Sample_title','!Sample_geo_accession')}
    samples = dict(zip(meta['!Sample_title'],meta['!Sample_geo_accession']))
    titles = [prefix + str(rep) for prefix in ('RNA-MCF7-D0-R','RNA-MCF7-EMT-D6-R','RNA-MCF7-EMT-D12-R') for rep in (1,2)]
    ordered = [samples[t] for t in titles]
    if ordered != ['GSM7884115','GSM7884116','GSM7884129','GSM7884130','GSM7884131','GSM7884132']:
        raise ValueError('Granada sample assignments do not match the protocol')
    ids, by_symbol = defaultdict(set), defaultdict(set)
    with gzip.open(annotation,'rt') as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            gid, symbol = row['entrez_id'], row['symbol']
            if gid and symbol and row['status']=='Approved':
                ids[gid].add(symbol)
                by_symbol[symbol].add(gid)
    eligible, totals = {}, np.zeros(6, dtype=np.int64)
    seen = set()
    with gzip.open(directory/COUNT, 'rt') as stream:
        columns = next(stream).rstrip().split('\t')
        if len(columns) != len(set(columns)):
            raise ValueError('Repeated Granada column')
        positions = [columns.index(g) for g in ordered]
        for line in stream:
            fields = line.rstrip().split('\t')
            gid = fields[0]
            if gid in seen or len(fields) != len(columns):
                raise ValueError('Ambiguous Granada count row')
            seen.add(gid)
            values = np.array([int(fields[i]) for i in positions])
            if min(values)<0:
                raise ValueError('Negative Granada count')
            totals += values
            if min(values)>=10 and len(ids[gid])==1:
                symbol = next(iter(ids[gid]))
                if len(by_symbol[symbol])==1:
                    eligible[symbol] = values
    return eligible, totals, ordered


def granada(directory, annotation, frozen, native_genes, control):
    counts, totals, samples = granada_counts(directory, annotation)
    memory = frozen['fractions'][control]
    single = frozen['MCF7'][control]
    panel = sorted(counts.keys() & single['EGF'].keys() & single['TGFB1'].keys())
    held, scored, error_traces = {}, {}, {}
    for name, genes in (('all', panel), ('native', [g for g in panel if g in native_genes])):
        held[name] = len(genes)
        errors = defaultdict(list)
        for g in genes:
            logs = np.log2(counts[g]/totals)
            initial = logs[2:4] - logs[:2]
            outcome = logs[4:] - logs[:2]
            starts = [single[lig][g]['start'] for lig in ('EGF','TGFB1')]
            nearest = [single[lig][g]['day3'] for lig in ('EGF','TGFB1')]
            rho = memory['by_gene'].get(g,memory['shared'])
            iters = [('donor_mean', [mean(starts)], [mean(outcome)]),
                     ('donor_sum', [sum(starts)], [mean(outcome)]),
                     ('donor_EGF', [starts[0]], [mean(outcome)]),
                     ('donor_TGFB1', [starts[1]], [mean(outcome)]),
                     ('measured_cross_replicate', initial, outcome[::-1]),
                     ('measured_pooled', [mean(initial)], [mean(outcome)])]
            for label, seeds, targets in iters:
                pairs = defaultdict(list)
                for seed,target in zip(seeds,targets):
                    pred = predictions(seed,6,memory['shared'],rho,6)
                    if label.startswith('donor_'):
                        pred['nearest_donor'] = {'donor_mean':mean(nearest),'donor_sum':sum(nearest),
                                                 'donor_EGF':nearest[0],'donor_TGFB1':nearest[1]}[label]
                    for m,v in pred.items():
                        pairs[m].append(abs(v-target))
                for method, deviations in pairs.items():
                    errors[(label,method)].append(mean(deviations))
        for (label,m), values in errors.items():
            scored.setdefault(name,{}).setdefault(label,{})[m] = mean(values)
        error_traces[name] = {'genes': genes, 'paired_gene_error_change':
                              {label: (np.array(errors[label,'gene_memory'])-errors[label,'common_memory']).tolist()
                               for label in ('donor_mean','measured_cross_replicate')}}
    return {'scored_genes':held, 'mae':scored, 'paired':error_traces, 'sample_totals':dict(zip(samples,totals.tolist()))}


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sources',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    results=ROOT/'results'
    frozen_file=results/'withdrawal_persistence_frozen.json.gz'
    frozen=read(frozen_file)
    if frozen['code_sha256'] != hash_file(ROOT/'scripts/withdrawal_persistence.py') or frozen['plan_sha256'] != hash_file(ROOT/'docs/WITHDRAWAL_PERSISTENCE_PLAN.md'):
        raise ValueError('Frozen model and protocol no longer match')
    native=set(read(results/'tgfb_lab_consensus_fit.json.gz')['gains'])
    validation = read(results/'tgfb_withdrawal.json.gz')
    annotation=args.sources/'tgfb-lab-consensus/Boston-audit-HGNC-complete-set.txt.gz'
    out={'MCF10A':mcf10a(validation,frozen['fractions'][0],native),
         'Granada_primary':granada(args.sources/'weakness-rna',annotation,frozen,native,0),
         'Granada_swapped_Cook_controls':granada(args.sources/'weakness-rna',annotation,frozen,native,1),
         'pinned_sources':PINS, 'hgnc_sha256':hash_file(annotation),'fit_sha256':hash_file(frozen_file),
         'scorer_sha256':hash_file(Path(__file__))}
    save(args.output,out)
