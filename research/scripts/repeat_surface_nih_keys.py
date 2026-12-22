"""Metadata-only keys for unsorted Liu et al. PBMC lanes from GSE161918."""

import argparse
from collections import Counter
import csv
import gzip
from pathlib import Path
import re
import tarfile

import numpy as np

from scripts.repeat_surface_data import marker_indices


LANES = {'B1': (1, 2, 3, 4, 5, 7, 8), 'B2': range(1, 17), 'B3': range(1, 17)}
TAGS = ('HTO1', 'HTO2', 'HTO3', 'HTO5')
CSP_FILE = re.compile(r'GSM\d+_(B[123])_10xlane(\d{1,2})_CSP_filtered_feature_bc_matrix\.h5')


def compatible_files(names):
    """Return one deposited CSP file per eligible channel. Never open a matrix."""
    channels = {}
    for name in names:
        match = CSP_FILE.fullmatch(name)
        if not match:
            continue
        batch, suffix = match.groups()
        lane = int(suffix)
        if lane not in LANES[batch]:
            continue
        expected = str(lane) if batch == 'B1' else f'{lane:02}'
        if suffix != expected or (batch, lane) in channels:
            raise ValueError('Ambiguous CSP lane')
        channels[batch, lane] = name
    if len(channels) != sum(map(len, LANES.values())):
        raise ValueError('Incomplete unsorted CSP file list')
    return channels


def choose_hash(high, low):
    """Combine four already-called Boolean flags, in HTO1,2,3,5 order."""
    high, low = np.asarray(high), np.asarray(low)
    if any(v.shape != (4,) or v.dtype != bool for v in (high, low)):
        raise ValueError('Expected exactly four Boolean calls per threshold')
    if high.sum() != 1 or not np.array_equal(high, low):
        return None
    return TAGS[high.argmax()]


def prepare(rows):
    """Map (batch, deposited donor prefix, single hash) to one visit."""
    keys, visits, alternative = {}, set(), set()
    for row in rows:
        if row['Pool'] == 'misassigned':
            continue
        batch, visit = row['Batch'], row['Timepoint']
        donor, tag = row['x'].rsplit('_', 1)
        if not donor or '_' in donor or tag not in TAGS or batch not in LANES:
            raise ValueError('Unrecognized assignment key')
        # In B1 the sorted aliquots carry different HTOs in the same lanes.
        if batch == 'B1' and row['Sorted'] == 'Y':
            continue
        if (row['Sorted'] != ('N' if batch == 'B1' else 'na')
                or tag != 'HTO' + row['Pool']
                or (batch == 'B1' and tag not in ('HTO1', 'HTO2'))
                or (batch == 'B2' and tag == 'HTO5')):
            raise ValueError('Unexpected batch, hash or sort flag')
        if donor == 'CHI014':
            continue
        if row['Subject'] != donor:
            if visit != 'HC' or batch != 'B2' or row['Subject'] not in (donor + '_PBMC', donor + '_bc'):
                raise ValueError('Unresolved control or assignment alias')
            alternative.add((donor, row['Subject'].split('_')[-1]))
            if row['Subject'] == donor + '_bc':
                continue
        key = (batch, donor, tag)
        if visit not in ('T0', 'T1', 'T2', 'T3', 'HC') or key in keys or (donor, visit) in visits:
            raise ValueError('Unknown visit or duplicate key')
        visits.add((donor, visit))
        keys[key] = visit
    if {d for d, arm in alternative if arm == 'bc'} != {d for d, arm in alternative if arm == 'PBMC'}:
        raise ValueError('Unpaired control aliquot')
    if any(v != 'HC' and (d, 'HC') in visits for d, v in visits):
        raise ValueError('Participant has incompatible visits')
    return keys


def visit_key(keys):
    """Choose one earliest metadata-listed unsorted visit before cell eligibility filtering."""
    first = {}
    for key, visit in keys.items():
        donor = key[1]
        if donor not in first or visit < keys[first[donor]]:
            first[donor] = key
    return first


def singlets(stream, expected, aliases=None):
    """Project only the barcode, singlet flag and assigned donor token for one lane."""
    header = stream.readline().rstrip().split(b'\t')
    columns = [header.index(k) for k in (b'BARCODE', b'DROPLET.TYPE', b'BEST.GUESS')]
    if aliases is None:
        aliases = {}
    seen, calls = set(), {}
    for row in stream:
        fields = row.rstrip(b'\r\n').split(b'\t', max(columns) + 1)
        barcode, flag, pair = (fields[i] for i in columns)
        if barcode in seen or len(barcode) != 18 or not barcode.endswith(b'-1'):
            raise ValueError('Nonunique or unexpected lane barcode')
        seen.add(barcode)
        if flag != b'SNG':
            continue
        token, other, _ = pair.decode('ascii').split(',')
        donor = token.partition('_')[0]
        if token != other or token != aliases.setdefault(donor, token):
            raise ValueError('Ambiguous singlet donor prefix')
        calls[barcode.decode('ascii')] = donor
    if set(calls.values()) != expected:
        raise ValueError('Lane donor assignments differ from the batch key')
    return calls


def channel_calls(archive, keys):
    """Yield one dictionary of lane-local singlets at a time. Exhaust for inventory check."""
    pending = {(b, n) for b in LANES for n in LANES[b]}
    aliases = {batch: {} for batch in LANES}
    with tarfile.open(archive, 'r|gz') as bundle:
        for item in bundle:
            if not item.isfile():
                continue
            match = re.fullmatch(r'(B[123])_10xlane(\d{1,2})_demuxed\.best', Path(item.name).name)
            if not match:
                raise ValueError('Unexpected demultiplexing archive member')
            batch, suffix = match.groups()
            lane = int(suffix)
            if lane not in LANES[batch]:
                continue
            if (batch, lane) not in pending:
                raise ValueError('Repeated assignment lane')
            pending.remove((batch, lane))
            expected = {donor for b, donor, _ in keys if b == batch} | {'CHI014'}
            with bundle.extractfile(item) as stream:
                calls = singlets(stream, expected, aliases[batch])
            yield (batch, lane), calls
    if pending:
        raise ValueError('Incomplete demultiplexing archive')


def lookup(keys, batch, lane, droplet_type, best_guess, tag):
    """Join one lane-local demultiplexing call to an unambiguous single HTO call."""
    if droplet_type != 'SNG' or lane not in LANES.get(batch, ()) or tag not in TAGS:
        return None
    parts = best_guess.split(',')
    if len(parts) != 1 and (len(parts) != 3 or parts[0] != parts[1]):
        return None
    donor = parts[0].partition('_')[0]
    visit = keys.get((batch, donor, tag))
    return (donor, visit) if visit else None


def read_metadata(directory):
    labels = (directory / 'liu-name.txt').read_text().splitlines()
    if (labels != (directory / 'liu-id.txt').read_text().splitlines()
            or len(labels) != 202 or labels[:10] != [f'HTO{i}' for i in range(1, 11)]):
        raise ValueError('Unexpected antibody feature names')
    columns = marker_indices(labels)
    with (directory / 'liu-files.txt').open() as stream:
        files = compatible_files(row['Name'] for row in csv.DictReader(stream, delimiter='\t'))
    with gzip.open(directory / 'liu-hashtags.csv.gz', 'rt') as stream:
        keys = prepare(csv.DictReader(stream))
    return keys, files, columns


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--demux', type=Path, help='Optional demuxletResults.tar.gz metadata')
    args = parser.parse_args()
    keys, files, columns = read_metadata(args.directory)
    if args.demux:
        verified = Counter((b, len(set(calls.values()))) for (b, _), calls in channel_calls(args.demux, keys))
        print('Verified lanes per (batch, assignment prefix total)', dict(verified))
    earliest = visit_key(keys)
    print('Zero-based marker positions', columns)
    print('Available visits', len(keys), 'Earliest per participant', len(earliest))
    print('Participants per batch', dict(Counter(key[0] for key in earliest.values())))
    for channel, filename in sorted(files.items()):
        print(*channel, filename)
