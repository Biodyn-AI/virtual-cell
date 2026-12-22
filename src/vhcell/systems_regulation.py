"""Compile signed human interactions and human turnover measurements for the EGF model."""
import csv
import gzip
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import isclose, isfinite, log, sqrt
from pathlib import Path
import tarfile

import numpy as np


def consensus_edges(rows, symbols, transcription):
    """Expand only fully identified TF complexes. Conflicting signs invalidate a pair."""
    weights = {}
    conflict = set()
    for row in rows:
        if row['is_directed'] != 'True' or row['consensus_direction'] != 'True':
            continue
        signs = row['consensus_stimulation'], row['consensus_inhibition']
        if signs not in (('True','False'), ('False','True')):
            continue
        source, target = row['source_genesymbol'], row['target_genesymbol']
        if target not in symbols or row['target'].startswith('COMPLEX:'):
            continue
        complex_tf = row['source'].startswith('COMPLEX:')
        if complex_tf and not transcription:
            continue
        components = source.split('_') if complex_tf else [source]
        if not all(name in symbols for name in components):
            continue
        value = (1. if signs[0] == 'True' else -1.) / len(components)
        for regulator in components:
            key = regulator, target
            previous = weights.get(key, 0.)
            if value*previous < 0:
                conflict.add(key)
            elif abs(value) > abs(previous):
                weights[key] = value
    return {k:v for k,v in weights.items() if k not in conflict}


def supported_half_time(counts, spike):
    """Apply the historical two-replicate, two-standard 2-to-6-hour loss rule."""
    counts = np.asarray(counts)
    if not np.isfinite(counts).all() or counts.min() < 10:
        return None
    scaled = counts[None, :] / spike
    rates = -np.log(scaled[:, 2:] / scaled[:, :2])
    if rates.min() <= 0 or rates.max() > 3*rates.min():
        return None
    pooled = scaled[:, 2:].sum(1) / scaled[:, :2].sum(1)
    return float(np.clip(-240*log(2)/np.log(pooled).mean(), 15., 1440.))


def assay_clocks(tables, catalog, spike):
    """Match unambiguous exonic rows using both HGNC symbol and stable Ensembl ID."""
    if len(tables) != 4 or spike.shape != (2,4) or not np.isfinite(spike).all() or spike.min() <= 0:
        raise ValueError('Require four harvest samples and two positive standards')
    records = []
    for rows in tables:
        sample = {}
        for row in rows:
            if len(row) != 13:
                raise ValueError('Malformed genic feature')
            if row[7] != 'exon_sense':
                continue
            accession, _, gene = row[3].partition('/')
            if gene not in catalog:
                continue
            if gene in sample or accession.partition('.')[0] != catalog[gene][0]:
                sample[gene] = None
                continue
            sample[gene] = ((row[0], row[1], row[2], row[5], int(row[6]), int(row[9])), float(row[10]))
        records.append(sample)
    rates, spans = {}, {}
    for gene in sorted(set.intersection(*(set(record) for record in records))):
        values = [s[gene] for s in records]
        if None in values or len({v[0] for v in values}) != 1:
            continue
        span = values[0][0][4]
        if span > 0:
            spans[gene] = span
        half = supported_half_time([v[1] for v in values], spike)
        if half is not None:
            rates[gene] = half
    return rates, spans


def _unique(rows, position, symbols):
    groups = defaultdict(list)
    for row in rows:
        if row[position] in symbols:
            groups[row[position]].append(row)
    return {name:items[0] for name,items in groups.items() if len(items) == 1}


def _fit(row):
    # Both 14-column fit blocks must be coherent. Neither is assigned to an EGF arm.
    try:
        tau, offset, uncertainty, half, error, r2 = (float(row[i]) for i in (2,4,5,8,9,12))
    except ValueError:
        return None
    if (all(map(isfinite, (tau, offset, uncertainty, half, error, r2)))
            and 0 < tau <= 72 and 0 < uncertainty < 12 and error > 0 and offset > 0
            and isclose(half, tau*log(2), rel_tol=2.e-5)):
        return half
    return None


def protein_clocks(ruler, pulse, symbols):
    single = _unique(ruler, 4, symbols)
    half, demand = {}, {}
    for gene, row in _unique(pulse, 1, symbols).items():
        if len(row) != 31:
            raise ValueError('Unexpected pulse-SILAC row')
        first, second = _fit(row[3:17]), _fit(row[17:])
        if first is None or second is None:
            continue
        half[gene] = 60*sqrt(first*second)
        if gene in single and single[gene][3] == row[0]:
            r = single[gene]
            mass = float(r[2])*float(r[6])
            if isfinite(mass) and mass > 0:
                demand[gene] = mass / half[gene]
    return half, demand


def _supplement(path, delimiter, count):
    with tarfile.open(path) as archive:
        entry, = archive.getmembers()
        if not entry.isfile() or entry.size > 4_000_000:
            raise ValueError('Unexpected supplementary file')
        with io.TextIOWrapper(archive.extractfile(entry)) as stream:
            header, *rows = csv.reader(stream, delimiter=delimiter)
    if len(rows) != count or any(len(row) != len(header) for row in rows):
        raise ValueError('Incomplete table')
    return rows


@dataclass
class Evidence:
    catalog: dict
    signaling: dict
    transcription: dict
    rna_minutes: dict
    spans: dict
    protein_minutes: dict
    demand: dict


def load_evidence(folder: Path, chase_fit: Path):
    with (folder/'hgnc_complete_set.txt').open() as stream:
        catalog = {row['symbol']:(row['ensembl_gene_id'],row['location'].split('p')[0].split('q')[0])
                   for row in csv.DictReader(stream, delimiter='\t')
                   if row['status'] == 'Approved' and row['locus_group'] == 'protein-coding gene'}
    networks = []
    for layer in ('signaling', 'collectri'):
        with (folder/(layer+'.tsv')).open() as stream:
            networks.append(consensus_edges(csv.DictReader(stream, delimiter='\t'),catalog,layer=='collectri'))
    with gzip.open(chase_fit) as stream:
        samples = json.load(stream)['samples']
    if [(s['hour'], s['rep']) for s in samples] != [(2,1),(2,2),(6,1),(6,2)]:
        raise ValueError('Unexpected labeling samples')
    spikes = np.array([[s[k]/s['spike_ng_each'] for s in samples]
                       for k in ('nMap_IVT_AGP23','nMap_IVT_OBF5')])
    tables = []
    for sample in samples:
        path = folder/(sample['feature']+'.tsv')
        if sha256(path.read_bytes()).hexdigest() != sample['sha256']:
            raise ValueError('Incorrect labeling input')
        tables.append(path)
    def rows(path):
        with path.open() as stream:
            yield from csv.reader(stream, delimiter='\t')
    rna, spans = assay_clocks([rows(p) for p in tables], catalog, spikes)
    ruler = _supplement(folder/'wellcomeopenres-3-15665-s0005.tgz', ',', 12233)
    pulse = _supplement(folder/'wellcomeopenres-3-15665-s0006.tgz', '\t', 9013)
    protein, demand = protein_clocks(ruler, pulse, catalog)
    return Evidence(catalog, *networks, rna, spans, protein, demand)
