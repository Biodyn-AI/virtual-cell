"""Prepare the archived MCF10A EGF-versus-PBS protein reference in two stages."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from math import isfinite, log2
from pathlib import Path
import re

import numpy as np


DATASET = 'transfer/massive/MSV000098762/'
SOURCES = {
    'gene': (DATASET+'search/abundance_gene_None.tsv',
             'f3797927b6f43e85aa9a1e00c503bd7377f514c13c6a1a1e874786e6ffe80ffb'),
    'annotation': (DATASET+'metadata/experiment_annotation.tsv',
                   'ee1d24734b844251df6d3cf5f986a1e3d695c36c631f0e8150f82d00d5d0249f'),
    'hgnc': ('hgnc/hgnc_complete_set.txt',
             '6df77ac3cbaeb86a6dce5e17d851ebb27b6b3cdcd2471a211a3d8464f00c54c4'),
}
CHANNELS = {'pbs_1hr':'126', 'egf_1hr':'128N', 'pbs_24hr':'131N', 'egf_24hr':'133C'}
MINUTES = [60, 1440]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, record):
    with path.open('x') as out:
        json.dump(record, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')


def annotated(rows, header):
    require([r['sample'] for r in rows] == header and len(set(header)) == len(header),
            'Assay columns and sample map must agree in order')
    require(len({r['channel'] for r in rows}) == len(rows), 'Repeated reporter channel')
    selected = {}
    for r in rows:
        if r['sample_name'] not in ('egf', 'pbs'):
            continue
        key = r['sample_name'] + '_' + r['condition']
        require(key == r['sample'] and r['plex'] == '03_mzml' and r['replicate'] == '1',
                'Unexpected EGF or control label')
        selected[key] = r['channel']
    require(selected == CHANNELS, 'Unexpected EGF and PBS reporters')


def project(stream):
    """Parse only the first and third TSV fields, never decoding reporter data."""
    for line in stream:
        symbol, _, protein, _ = line.split(b'\t', 3)
        yield symbol.decode(), protein.decode()


def assign(hgnc, rows):
    """Resolve the symbol and require independent corroboration by protein accession."""
    current, coding = set(), set()
    previous, owners = defaultdict(set), defaultdict(set)
    for row in hgnc:
        if row['status'] != 'Approved':
            continue
        symbol = row['symbol']
        current.add(symbol)
        if row['locus_group'] == 'protein-coding gene':
            coding.add(symbol)
        for old in row['prev_symbol'].split('|'):
            if old:
                previous[old].add(symbol)
        for protein in row['uniprot_ids'].split('|'):
            if protein:
                owners[protein].add(symbol)
    names = {old: next(iter(matches)) for old, matches in previous.items() if len(matches) == 1}
    names.update({g:g for g in current})
    counts = Counter(names.get(raw) for raw, _ in rows)
    audit, kept = Counter(), {}
    for raw, accession in rows:
        gene = names.get(raw)
        if gene is None:
            reason = 'unknown_or_ambiguous'
        elif gene not in coding:
            reason = 'not_protein_coding'
        elif counts[gene] != 1:
            reason = 'multiple_rows'
        elif not re.fullmatch(r'[A-Z0-9]{6,10}(?:-[1-9][0-9]*)?', accession):
            reason = 'invalid_or_multiple_accessions'
        elif owners.get(accession.split('-')[0]) != {gene}:
            reason = 'unconfirmed_accession'
        else:
            reason = 'included_current' if raw == gene else 'included_previous'
            kept[gene] = (raw, accession)
        audit[reason] += 1
    return kept, dict(audit)


def design(paths, out):
    with paths['annotation'].open() as meta, paths['gene'].open('rb') as source:
        header = source.readline().decode().rstrip().split('\t')
        require(header[:5] == ['Index','NumberPSM','ProteinID','MaxPepProb','ReferenceIntensity'],
                'Unexpected assay metadata columns')
        annotated(list(csv.DictReader(meta, delimiter='\t')), header[5:])
        rows = list(project(source))
    require(len(rows) == 7313, 'Unexpected gene row count')
    with paths['hgnc'].open() as table:
        kept, audit = assign(csv.DictReader(table, delimiter='\t'), rows)
    require(kept and sum(audit.values()) == len(rows), 'Missing gene assignments')
    write_json(out/'design.json', {'genes':sorted(kept), 'minutes':MINUTES})
    write_json(out/'mapping.json', kept)
    write_json(out/'registration.json', dict(sources=SOURCES, channels=CHANNELS, source_rows=len(rows),
               counts=audit, genes=len(kept), design=sha(out/'design.json'), mapping=sha(out/'mapping.json')))
    print('Design', len(kept), audit, sha(out/'design.json'))


def contrast(egf, pbs):
    try:
        ligand, control = float(egf), float(pbs)
    except (TypeError, ValueError):
        return np.nan
    if not all(isfinite(x) and x > 0. for x in (ligand, control)):
        return np.nan
    return log2(ligand/control)


def extract_rows(kept, rows):
    keys = {tuple(kept[g]):i for i,g in enumerate(sorted(kept))}
    require(len(keys) == len(kept), 'Multiple genes for a single protein')
    seen = set()
    values = np.full((len(kept),2), np.nan, dtype=np.float64)
    quality = np.zeros(len(kept), dtype=bool)
    for row in rows:
        key = row['Index'], row['ProteinID']
        if key not in keys:
            continue
        require(key not in seen, 'Repeated source key')
        seen.add(key)
        j = keys[key]
        for k, hour in enumerate(('1hr', '24hr')):
            values[j, k] = contrast(row['egf_'+hour], row['pbs_'+hour])
        spectra = float(row['NumberPSM'])
        require(spectra.is_integer() and spectra >= 0, 'Invalid number of spectra')
        quality[j] = spectra >= 3
    require(seen == set(keys) and not np.isinf(values).any(), 'Incomplete extraction')
    return values, quality


def readback(path, genes):
    with np.load(path, allow_pickle=False) as archive:
        require(set(archive.files) == {'genes','minutes','log2fc'}, 'Unexpected score fields')
        symbol, times, obs = (archive[k] for k in ('genes','minutes','log2fc'))
    require(symbol.dtype.kind == 'U' and symbol.tolist() == genes, 'Wrong symbol order')
    require(times.dtype == np.int64 and times.tolist() == MINUTES, 'Wrong time order')
    require(obs.dtype == np.float64 and obs.shape == (len(genes),2) and not np.isinf(obs).any(),
            'Wrong protein array')
    return obs


def extract(paths, out, pin):
    require(pin == sha(out/'registration.json'), 'Unverified registration')
    registration = json.loads((out/'registration.json').read_text())
    for key in ('design','mapping'):
        require(sha(out/(key+'.json')) == registration[key], 'Changed '+key)
    kept = json.loads((out/'mapping.json').read_text())
    genes = sorted(kept)
    require(json.loads((out/'design.json').read_text()) == {'genes':genes, 'minutes':MINUTES},
            'Design and source assignment disagree')
    with paths['gene'].open() as stream:
        values, quality = extract_rows(kept, csv.DictReader(stream, delimiter='\t'))
    dest = out/'score_only'
    dest.mkdir()
    with (dest/'protein.npz').open('xb') as handle:
        np.savez_compressed(handle, genes=np.asarray(genes), minutes=np.asarray(MINUTES, dtype=np.int64),
                            log2fc=values)
    np.testing.assert_array_equal(readback(dest/'protein.npz', genes), values)
    with (dest/'quality.npz').open('xb') as handle:
        np.savez_compressed(handle, genes=np.asarray(genes), psm3=quality)
    valid = np.isfinite(values)
    write_json(dest/'coverage.json', dict(registration=pin, genes=len(genes), valid=valid.sum(0).tolist(),
               complete=int(valid.all(1).sum()), psm3=int(quality.sum()),
               psm3_complete=int((quality & valid.all(1)).sum()), psm3_valid=valid[quality].sum(0).tolist(),
               protein=sha(dest/'protein.npz'), quality=sha(dest/'quality.npz')))
    print('Extracted', len(genes), 'complete', valid.all(1).sum(), 'PSM3', quality.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['design','extract'])
    parser.add_argument('archive', type=Path, help='Archived assay-sources root')
    parser.add_argument('output', type=Path)
    parser.add_argument('--registration', help='SHA256 of registration.json from design stage')
    args = parser.parse_args()
    paths = {key:args.archive / spec[0] for key,spec in SOURCES.items()}
    for key,path in paths.items():
        require(sha(path) == SOURCES[key][1], 'Changed source file '+key)
    if args.stage == 'design':
        args.output.mkdir(parents=True, exist_ok=True)
        design(paths, args.output)
    else:
        extract(paths, args.output, args.registration)


if __name__ == '__main__':
    main()
