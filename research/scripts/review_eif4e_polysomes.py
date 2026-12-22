"""Audit six raw MCF10A polysome arrays against frozen EIF4E gate scenarios."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from math import isfinite, log2
from pathlib import Path
from statistics import median
import struct

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
FORECAST = '9891ed14fb1c969677cc695390f2307a321a54915eed36305eaeac6c871f987e'
GENES = {'DUSP6':'1848','FOS':'2353','MYC':'4609','ATR':'545','EIF4EBP1':'1978','GRB2':'2885',
         'MAPK1':'5594','RPS6KA4':'8986','TNFRSF10A':'8797','EIF4E':'1977'}
SAMPLES = [f'GSM170869{i}' for i in range(4,10)]


def fraction_contrasts(values):
    if len(values) != 6 or not all(isfinite(v) for v in values):
        raise ValueError('Expected six finite fraction abundances')
    total, light, heavy = [values[i+3]-values[i] for i in range(3)]
    return dict(total=total, light=light, heavy=heavy, heavy_minus_light=heavy-light, heavy_minus_total=heavy-total)


def signed_rank_presence(pm, mm):
    pm, mm = np.asarray(pm, dtype=float), np.asarray(mm, dtype=float)
    keep = (mm < 46000) & (pm+mm > 0)
    scores = (pm[keep]-mm[keep])/(pm[keep]+mm[keep])-.015
    scores = scores[scores != 0]
    if not len(scores):
        return float('nan')
    # Exact one-sided null for the PM/MM discrimination statistic. Doubled ranks handle ties.
    ranks = np.asarray(2*rankdata(np.abs(scores)), dtype=int)
    positive = sum(ranks[scores > 0])
    counts = {0: 1}
    for rank in ranks:
        added = {k+rank: v for k, v in counts.items()}
        for k, v in added.items():
            counts[k] = counts.get(k, 0)+v
    return sum(v for k, v in counts.items() if k >= positive)/2**len(ranks)


def raw_pm(path):
    body = path.read_bytes()
    if struct.unpack_from('<5i', body) != (64,4,732,732,535824):
        raise ValueError('Unexpected XDA CEL grid or version')
    pos = 20
    for _ in range(3):
        size, = struct.unpack_from('<i', body, pos)
        pos += 4 + size
    pos += 4*4  # margin, outlier count, masked count and subgrid count
    dtype = np.dtype([('mean','<f4'), ('sd','<f4'), ('pixels','<i2')])
    cells = np.frombuffer(body, dtype=dtype, count=732*732, offset=pos)
    if np.any(~np.isfinite(cells['mean'])) or np.any(cells['mean'] < 0):
        raise ValueError('Invalid intensity block')
    return cells['mean']


def original_probes(directory):
    out = {g: [] for g in GENES}
    with gzip.open(directory/'GPL571.annot.gz', 'rt') as stream:
        for line in stream:
            if line.startswith('!platform_table_begin'):
                break
        for row in csv.DictReader(stream, delimiter='\t'):
            symbol = row['Gene symbol']
            if symbol in GENES and row['Gene ID'] == GENES[symbol]:
                out[symbol].append(row['ID'])
    return out


def expression_table(path, selected, geo=False):
    with (gzip.open(path, 'rt') if geo else path.open()) as stream:
        for line in stream:
            if (geo and line.startswith('!series_matrix_table_begin')) or (not geo and not line.startswith('#')):
                break
        header = next(csv.reader([stream.readline() if geo else line], delimiter='\t'))
        sample_ids = [x.split('_')[0] for x in header[1:]]
        if sample_ids != SAMPLES:
            raise ValueError('Array condition or fraction order differs: '+str(sample_ids))
        values = {}
        for row in csv.reader(stream, delimiter='\t'):
            if row[0] in selected:
                if row[0] in values:
                    raise ValueError('Duplicate probe '+row[0])
                nums = list(map(float, row[1:]))
                values[row[0]] = [log2(x) for x in nums] if geo else nums
    return values


def combined(records):
    if not records:
        return None
    return {k: median(row[k] for row in records) for k in records[0]}


def audit(directory):
    freeze = (ROOT/'results/eif4e_polysome_gate_forecast.json').read_bytes()
    if sha256(freeze).hexdigest() != FORECAST:
        raise ValueError('Native reaction forecast changed')
    registered = json.loads(freeze)
    if registered['native_laws'].keys() != GENES.keys()-{'EIF4E'}:
        raise ValueError('Registered translation panel changed')
    probes = original_probes(directory)
    target_ids = {p for row in probes.values() for p in row}
    original_path = directory/'vendor_rma/rma.summary.txt'
    entrez_path = directory/'entrez_rma/rma.summary.txt'
    filtered_path = directory/'GSE69780_series_matrix.txt.gz'
    original = expression_table(original_path, target_ids)
    selected = expression_table(filtered_path, target_ids, geo=True)
    entrez = expression_table(entrez_path, {i+'_at' for i in GENES.values()})
    if original.keys() != target_ids:
        raise ValueError('Incomplete original probe summary')
    raw_arrays = [raw_pm(next(directory.glob(acc+'*.CEL'))) for acc in SAMPLES]
    detection = {}
    with gzip.open(directory/'HG-U133A_2.pairs.tsv.gz', 'rt') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            probe = row['probeset_id']
            if probe in target_ids:
                pm = list(map(int, row['pm_zero_based'].split(',')))
                mm = list(map(int, row['mm_zero_based'].split(',')))
                ps = [signed_rank_presence(cel[pm],cel[mm]) for cel in raw_arrays]
                detection[probe] = [p if isfinite(p) else None for p in ps]
    rows = {}
    for gene, ids in probes.items():
        contrasts = {p: fraction_contrasts(original[p]) for p in ids}
        complete = [p for p in ids if all(x is not None and x < .04 for x in detection[p])]
        eid = GENES[gene]+'_at'
        rows[gene] = dict(probes=contrasts, log2_abundance={p:original[p] for p in ids},
                          detection_p={p:detection[p] for p in ids}, all_present=complete,
                          vendor=combined(list(contrasts.values())), vendor_present=combined([contrasts[p] for p in complete]),
                          entrez=fraction_contrasts(entrez[eid]) if eid in entrez else None,
                          submitted={p:fraction_contrasts(selected[p]) for p in ids if p in selected})
    counts = {}
    for mapping in ['vendor','vendor_present','entrez']:
        counts[mapping] = {}
        for observable in ['heavy_minus_light','heavy_minus_total']:
            values = [r[mapping][observable] for g,r in rows.items() if g != 'EIF4E' and r[mapping] is not None]
            counts[mapping][observable] = {str(c):dict(up=sum(x>c for x in values), down=sum(x < -c for x in values),
                flat=sum(abs(x)<=c for x in values), n=len(values)) for c in (0.,.1)}
    source_files = [original_path, entrez_path, filtered_path, directory/'GSE69780_RAW.tar', directory/'GPL571.annot.gz',
                    directory/'HG-U133A_2.pairs.tsv.gz',directory/'HG-U133A_2.spf',directory/'brainarray_hgu133a2_entrez.cdf.gz',
                    directory/'hgu133a2cdf_2.18.0.tar.gz', *sorted(directory.glob('GSM*.CEL'))]
    return dict(genes=rows, direction_counts=counts, samples=SAMPLES, forecast_sha256=FORECAST,
                source_sha256={s.name if s.name!='rma.summary.txt' else str(s.relative_to(directory)):
                    sha256(s.read_bytes()).hexdigest() for s in source_files})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path)
    args = cli.parse_args()
    payload = json.dumps(audit(args.directory), sort_keys=True, indent=2, allow_nan=False)+'\n'
    out = ROOT/'results/eif4e_polysome_observations.json'
    if out.exists() and out.read_text() != payload:
        raise ValueError('Different polysome readback already present')
    out.write_text(payload)
    print(sha256(payload.encode()).hexdigest())
