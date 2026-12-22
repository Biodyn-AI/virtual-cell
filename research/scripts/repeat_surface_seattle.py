"""Split the Su et al. PBMC protein panels using only participant and visible cell data."""
import argparse
import csv
import gzip
import hashlib
import json
import re
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts.repeat_surface_data import BACKBONE, TARGETS, input_order


FILES = 'https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/357/E-MTAB-9357/Files/'
SDRF_SHA256 = 'a3ed7ce93c21f708fb22cd09519d11af1fe473a74e5e3c07368f34cffc959c5a'
ANTIGENS = ('CD3', 'CD20', 'CD25', 'CD27-1', 'CD45RO', 'CD69-1', 'CD57_Recombinant',
            'CD127_IL-7RA', 'TIGIT_VSTM3', 'CD226_DNAM-1', 'CD279_PD-1', 'CD103_Integrin-AE',
            'CD107A_LAMP-1', 'CD155_PVR', 'CD275_B7-H2_ICOSL', 'CD154', 'CD278_ICOS',
            'CD196_CCR6', 'CD185_CXCR5', 'CD1C-1', 'CD4-1', 'CD8', 'CD14-1', 'CD19-1',
            'CD56_NCAM', 'CD45RA', 'HLA-DR')


class Sample(NamedTuple):
    person: str
    name: str
    filename: str


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def samples(metadata):
    """Cross-check INCOV identifiers, visits, replicate records and indexed files."""
    links = set(re.findall(r'href="([^"]+)"', (metadata/'su-files.html').read_text()))
    records = []
    with (metadata/'su-study.tsv').open(newline='') as stream:
        reader = csv.reader(stream, delimiter='\t')
        header = next(reader)
        for fields in reader:
            row = dict(zip(header, fields, strict=True))
            person, sample = row['Characteristics[individual]'], row['Source Name']
            if person.startswith('Healthy_') and row['Characteristics[disease]'] == 'normal':
                continue
            visit = sample[-2:]
            if not (re.fullmatch(r'INCOV[0-9]{3}', person) and person != 'INCOV000'
                    and row['Characteristics[disease]'] == 'COVID-19' and visit in ('BL', 'AC')
                    and sample == person+'-'+visit == row['Assay Name'] == row['Extract Name']
                    and row['Characteristics[sampling time point]'] == row['Factor Value[sampling time point]']
                    and row['Characteristics[sampling time point]'] in (visit, sample)):
                raise ValueError('Unresolved participant or visit')
            files = [value for key, value in zip(header, fields)
                     if key == 'Derived Array Data File' and '_pbmc_pro_library_' in value]
            suffix = f"{int(person[5:])}_{1 if visit == 'BL' else 2}"
            expected = f'heathlab_dc_9_17_pbmc_pro_library_{suffix}.txt.gz'
            if files != [expected] or expected not in links:
                raise ValueError('Unresolved PBMC protein file')
            records.append(Sample(person, sample, expected))
    if not records or len(records) != len(set(records)):
        raise ValueError('No samples or repeated visits')
    return sorted(records)


INTEGER = re.compile(rb'[0-9]{1,10}(?:\.0+)?')


def count(field):
    """Reject transformed data without echoing any measured value."""
    if not INTEGER.fullmatch(field) or (n := int(field.partition(b'.')[0])) > 2**31-1:
        raise ValueError('Expected raw nonnegative integer antibody counts')
    return n


def read_panel(path, selected=None):
    """Read the backbone of every cell or targets of the specified barcodes only."""
    ids, values = [], []
    with gzip.open(path, 'rb') as stream:
        header = next(stream).decode().rstrip('\r\n').split('\t')[1:]
        if any(header.count(k) != 1 for k in ANTIGENS):
            raise ValueError('Ambiguous or missing antibody marker')
        names = ANTIGENS[:20] if selected is None else ANTIGENS[20:]
        columns = [1+header.index(k) for k in names]
        keep = None if selected is None else set(selected)
        for line in stream:
            barcode = line.partition(b'\t')[0].decode()
            if keep is not None and barcode not in keep:
                continue
            fields = line.rstrip(b'\r\n').split(b'\t')
            if len(fields) != len(header)+1:
                raise ValueError('Ragged PBMC table')
            ids.append(barcode)
            values.append([count(fields[j]) for j in columns])
    index = {key:i for i,key in enumerate(ids)}
    if not index or '' in index or len(index) != len(ids):
        raise ValueError('Missing or duplicated cell barcode')
    matrix = np.asarray(values, dtype=np.int32)
    if selected is None:
        return np.asarray(ids), matrix
    if keep != set(ids):
        raise ValueError('Missing selected barcode')
    return matrix[[index[key] for key in selected]]


def verify_forecasts(root, names):
    """Require the sealed file manifest and an input-bound forecast per participant."""
    manifest = root/'issued.sha256'
    if json.loads((root/'issued.json').read_text())['release'] != digest(manifest):
        raise ValueError('Forecast manifest changed')
    seen = set()
    for line in manifest.read_text().splitlines():
        expected, relative = line.split('  ', 1)
        path = root/relative
        if digest(path) != expected:
            raise ValueError('Forecast release changed')
        if path.suffix != '.npz' or path.stem not in names or path.parent == root/'calibration':
            continue
        source = root/'calibration'/path.name
        with np.load(path) as bank, np.load(source) as calibration:
            if (bank['source'] != digest(source) or not np.array_equal(bank['ids'], calibration['ids'])
                    or bank['cdf'].shape[-3:] != (768,7,64)):
                raise ValueError('Forecast mismatch')
        seen.add(path.stem)
    if seen != set(names):
        raise ValueError('Forecast missing for a selected donor')


def extract(root, records, *, outcomes=False):
    """Choose one specimen per person before parsing any target counts."""
    chosen, donors, hashes = {}, {}, {}
    for person, visits in groupby(sorted(records), key=lambda s:s.person):
        best = 895
        name = 'Seattle-' + hashlib.sha256(f'Seattle/{person}'.encode()).hexdigest()[:16]
        for sample in visits:
            path = root/'sources'/sample.filename
            hashes[sample.filename] = digest(path)
            ids, x = read_panel(path)
            order = input_order(f'Seattle/{person}/{sample.name}', ids, x)
            if len(order) <= best:  # Sorted sample IDs settle ties.
                continue
            best = len(order)
            chosen[name] = (path, ids[order[:896]], x[order[:896]])
            donors[name] = dict(pool='unknown', visit=sample.name[-2:], count=len(ids), eligible=best,
                                sample_sha256=hashlib.sha256(sample.name.encode()).hexdigest())
    if not chosen:
        raise ValueError('No participants with 896 eligible cells')
    initial = len({record.person for record in records})
    info = dict(site='Seattle', mapping=dict(zip(BACKBONE+TARGETS, ANTIGENS, strict=True)),
                initial=initial, excluded=initial-len(chosen), donors=donors,
                archive_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                files_sha256=hashes)
    receipt = root/'Seattle.json'
    if (outcomes or receipt.exists()) and json.loads(receipt.read_text()) != info:
        raise ValueError('Seattle source or selection changed')
    if outcomes:
        verify_forecasts(root, chosen)
    folder = root/('outcomes' if outcomes else 'calibration')
    folder.mkdir(exist_ok=True)
    for name, (path, ids, x) in chosen.items():
        visible = dict(ids=ids[128:], reference_ids=ids[:128], x=x[:128], query=x[128:])
        if outcomes:
            with np.load(root/'calibration'/(name+'.npz')) as original:
                for key, values in visible.items():
                    np.testing.assert_array_equal(original[key], values)
            packet = dict(ids=ids[128:], y=read_panel(path, ids[128:]))
        else:
            packet = dict(**visible, y=read_panel(path, ids[:128]))
        target = folder/(name+'.npz')
        if target.exists():
            with np.load(target) as previous:
                for key, values in packet.items():
                    np.testing.assert_array_equal(previous[key], values)
        else:
            np.savez_compressed(target, **packet)
    if not receipt.exists():
        receipt.write_text(json.dumps(info, indent=2)+'\n')
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--urls', action='store_true')
    modes.add_argument('--check-backbone', type=Path)
    modes.add_argument('--outcomes', action='store_true')
    args = parser.parse_args()
    metadata = args.root/'metadata'
    if digest(metadata/'su-study.tsv') != SDRF_SHA256:
        parser.error('Unrecognized E-MTAB-9357 SDRF')
    roster = samples(metadata)
    if args.urls:
        print('\n'.join(FILES+s.filename for s in roster))
    elif args.check_backbone:
        read_panel(args.check_backbone)
        print('Backbone passes integer format check. Confirm raw units from source documentation.')
    else:
        report = extract(args.root, roster, outcomes=args.outcomes)
        print('Seattle', len(report['donors']), 'participants')
