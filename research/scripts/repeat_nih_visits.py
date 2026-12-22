"""Blinded four-tag channel and visit join for the GSE161918 PBMC deposit."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import NamedTuple

import h5py
import numpy as np
import pandas as pd

from scripts.repeat_surface_nih_keys import TAGS, channel_calls, compatible_files, prepare, visit_key


ARCHIVE_SHA256 = '2b26bbb92623f96915d91209b5d2ac1f7658fc0b24cd914350dffa3128bee066'
TAG_ROWS = (0, 1, 2, 4)


class Cell(NamedTuple):
    participant: str
    visit: str
    batch: str
    channel: int
    barcode: str


def read_points(dataset, offsets):
    """Request only the selected HTO positions, even within mixed HDF5 chunks."""
    counts = np.empty(len(offsets), dtype=np.int64)
    if len(offsets):
        space = dataset.id.get_space()
        space.select_elements(offsets.astype(np.uint64)[:, None])
        dataset.id.read(h5py.h5s.create_simple(counts.shape), space, counts)
    return counts


def read_lane(path):
    """Resolve the four tag positions independently in each 10x CSC file."""
    with h5py.File(path, 'r') as stream:
        matrix = stream['matrix']
        features, cells = matrix['shape'][:]
        # B1 deposits 202 feature labels, B2 and B3 deposit 203.
        if features not in (202, 203):
            raise ValueError('Unexpected CSP feature count')
        for field in ('features/id', 'features/name'):
            labels = matrix[field].asstr()[:]
            if len(labels) != features or any(np.flatnonzero(labels == tag).tolist() != [row]
                                              for tag, row in zip(TAGS, TAG_ROWS)):
                raise ValueError('Missing, duplicate or displaced HTO')
        barcodes = matrix['barcodes'].asstr()[:]
        if (len(set(barcodes)) != len(barcodes)
                or any(not re.fullmatch(r'[ACGT]{16}-1', code) for code in barcodes)):
            raise ValueError('Repeated or malformed CSP barcode')
        pointers = matrix['indptr'][:].astype(np.int64)
        indices = matrix['indices'][:]
        values = matrix['data']
        if (cells != len(barcodes)
                or pointers.shape != (len(barcodes) + 1,) or pointers[0] != 0
                or (np.diff(pointers) < 0).any() or pointers[-1] != len(indices)
                or indices.shape != values.shape or indices.ndim != 1
                or values.dtype.kind not in 'iu' or values.dtype.itemsize > 4):
            raise ValueError('Unexpected sparse CSP layout')
        # Structural indices locate tags. Never materialize the full value vector.
        offsets = np.flatnonzero(np.isin(indices, TAG_ROWS))
        column = np.searchsorted(pointers[1:], offsets, side='right')
        row = np.searchsorted(TAG_ROWS, indices[offsets])
        if len(np.unique(column * 4 + row)) != len(offsets):
            raise ValueError('Duplicate tag entry within a barcode')
        counts = np.zeros((len(barcodes), 4), dtype=np.int64)
        counts[column, row] = read_points(values, offsets)
        if (counts < 0).any():
            raise ValueError('Negative HTO value')
        return barcodes, counts


def tag_calls(counts, strict=False):
    """Apply the registered rule without using any expected donor or visit."""
    minimum, percent, fold = (50, 90, 16) if strict else (25, 80, 8)
    total = counts.sum(axis=1)
    second, first = np.sort(counts, axis=1)[:, -2:].T
    keep = ((total < 5000) & (first >= minimum) & (100 * first >= percent * total)
            & (first + 1 >= fold * (second + 1)))
    return np.where(keep, np.asarray(TAGS)[counts.argmax(axis=1)], '')


def assignment_keys(meta):
    columns = ['x', 'Pool', 'Batch', 'Sorted', 'Subject', 'Timepoint']
    rows = pd.read_csv(meta / 'liu-hashtags.csv.gz', usecols=columns, dtype=str,
                       na_filter=False).to_dict('records')
    # Keep sorted arms and technical standards for the contradiction check alone.
    listed = {(r['Batch'], *r['x'].rsplit('_', 1)) for r in rows if r['Pool'] != 'misassigned'}
    return prepare(rows), listed


def linked(root):
    """Yield (Cell, also_passes_strict_rule) for all mapped visits. Exhaust before use."""
    yield from _linked(root, None)


def _linked(root, audit):
    meta = root / 'metadata'
    lanes = root / 'reserved' / 'NIH'
    archive = meta / 'demuxletResults.fresh.tar.gz'
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != ARCHIVE_SHA256:
            raise ValueError('Unexpected demuxlet archive digest')
    with (meta / 'liu-files.txt').open() as stream:
        manifest = list(csv.DictReader(stream, delimiter='\t'))
    files = compatible_files(r['Name'] for r in manifest)
    sizes = {r['Name']: int(r['Size']) for r in manifest if r['Name'] in files.values()}
    if any((lanes / name).stat().st_size != sizes[name] for name in files.values()):
        raise ValueError('Wrong CSP file size')

    keys, listed = assignment_keys(meta)
    for (batch, channel), donors in channel_calls(archive, keys):
        barcodes, counts = read_lane(lanes / files[batch, channel])
        primary = tag_calls(counts)
        strict = tag_calls(counts, strict=True)
        if audit is not None:
            audit['channels'] += 1
            audit['csp_barcodes'] += len(barcodes)
        for barcode, tag, sensitive in zip(barcodes, primary, strict):
            donor = donors.get(barcode)
            if not donor:
                continue
            if audit is not None:
                audit['matched_singlets'] += 1
            if not tag:
                continue
            key = batch, donor, tag
            if audit is not None:
                for rule in (('primary', 'strict') if sensitive else ('primary',)):
                    audit[rule, batch, donor, key in listed] += 1
            if key in keys:
                yield Cell(donor, keys[key], batch, channel, barcode), bool(sensitive)


def summary(root):
    """Return only aggregates. Earliest visits are designated before seeing any tags."""
    keys, listed = assignment_keys(root / 'metadata')
    aliquots = Counter((b, d) for b, d, _ in listed)
    unsorted = Counter((b, d) for b, d, _ in keys)
    earliest = {(donor, keys[key], key[0]) for donor, key in visit_key(keys).items()}
    audit = Counter()
    visits = {'primary': Counter(), 'strict': Counter()}
    for cell, strict in _linked(root, audit):
        visits['primary'][cell[:3]] += 1
        if strict:
            visits['strict'][cell[:3]] += 1
    report = {name: audit[name] for name in ('channels', 'csp_barcodes', 'matched_singlets')}

    def diagnostic(rule, group):
        unknown = sum(audit[rule, b, d, False] for b, d in group)
        known = sum(audit[rule, b, d, True] for b, d in group)
        return {'called': unknown + known, 'unlisted': unknown}

    for rule, counts in visits.items():
        first = {key: counts[key] for key in earliest}
        eligible = [key for key, n in first.items() if n >= 896]
        pairs = {(b, d) for d, _, b in eligible}
        all_calls = diagnostic(rule, aliquots)
        report[rule] = {
            'called_singlets': all_calls['called'], 'contradictions': all_calls['unlisted'],
            'all_by_batch': {b: diagnostic(rule, [k for k in aliquots if k[0] == b])
                             for b in {k[0] for k in aliquots}},
            'eligible_donors': diagnostic(rule, pairs),
            'eligible_single_aliquot': sum(aliquots[pair] == 1 for pair in pairs),
            'eligible_by_visit_count': dict(Counter(unsorted[pair] for pair in pairs)),
            'eligible_earliest_cells': sum(first[key] for key in eligible),
            'mapped_cells': sum(counts.values()), 'visits': len(counts),
            'earliest_cells': sum(first.values()),
            'capacity': {k: sum(n >= k for n in first.values()) for k in (1, 128, 256, 512, 896, 1024)},
            'eligible_by_batch': dict(Counter(b for _, _, b in eligible)),
            'eligible_baseline_or_control': sum(v in ('T0', 'HC') for _, v, _ in eligible),
        }
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Directory containing metadata and reserved/NIH')
    print(json.dumps(summary(parser.parse_args().root), indent=2, sort_keys=True))
