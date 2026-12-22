"""Count eligible donors using the 20 visible antibodies only, never the missing seven."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from scripts.repeat_panel_projection import project
from scripts.repeat_surface_data import input_order, marker_indices
from scripts.repeat_surface_nih_keys import read_metadata, visit_key
from scripts.repeat_nih_visits import linked
from scripts.repeat_xvir_keys import HDF5, identifier_rows


def select(site, rows, ids, visible):
    if (len(rows) != len(ids) or len(set(ids)) != len(ids)
            or visible.shape != (len(ids), 20) or visible.min() < 0):
        raise ValueError('Ambiguous cells or incompatible backbone')
    grouped = defaultdict(list)
    for i, key in enumerate(rows):
        grouped[key].append(i)
    choices = {}
    valid = np.any(visible > 0, axis=1)
    for key, positions in grouped.items():
        person, sample, pool = key
        n = int(valid[positions].sum())
        rank = (-n, sample, int(pool))
        if n >= 896 and (person not in choices or rank < choices[person][0]):
            choices[person] = rank, pool, np.array(positions)
    selected = {}
    for person, ((negative, sample, _), pool, positions) in sorted(choices.items()):
        namespace = f'{site}/{person}/{sample}/{pool}'
        order = input_order(namespace, ids[positions], visible[positions])
        selected[person] = sample, pool, positions[order[:896]], -negative
    return selected


def panels(root, site, expected):
    inventory = json.loads((root/'public_antibodies.json').read_bytes())
    files = [row for row in inventory if row['site'] == site]
    if len(files) != expected or len(set(row['name'] for row in files)) != expected:
        raise ValueError('Study inventory is incomplete')
    for row in files:
        path = root/'reserved'/site/row['name']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Archive changed')
        yield path


def xvir(root):
    metadata = {}
    for library, person, sample, pool, code in identifier_rows(root/'metadata/gse291286-cells.rds'):
        if not code.startswith(library+'_') or code in metadata:
            raise ValueError('Unresolved barcode')
        metadata[code] = (person, sample, str(pool))
    rows, cells, backbone = [], [], []
    for path in panels(root, 'Xvir', 49):
        with h5py.File(path) as source:
            group = source['unknown']
            labels = group['gene_names'][:].astype(str).tolist()
            if any(labels.count(k) != 1 for k in HDF5):
                raise ValueError('Unexpected XVIR markers')
            ids = group['barcodes'][:].astype(str)
            rows.extend(metadata.pop(code) for code in ids)
            cells.append(ids)
            columns = [labels.index(k) for k in HDF5[:20]]
            backbone.append(project(group, np.arange(len(ids)), columns))
    if metadata:
        raise ValueError('Incomplete XVIR coverage')
    return rows, np.concatenate(cells), np.concatenate(backbone)


def first_visit(keys, assignments):
    first = {(person, keys[k], k[0]) for person, k in visit_key(keys).items()}
    lookup = defaultdict(dict)
    for cell, _ in assignments:
        person, visit, batch, lane, barcode = cell
        if (person, visit, batch) not in first:
            continue
        group = lookup[batch, lane]
        if barcode in group:
            raise ValueError('Repeated NIH lane barcode')
        group[barcode] = person, visit, batch.removeprefix('B')
    return lookup


def nih(root):
    keys, files, expected = read_metadata(root/'metadata')
    paths = {path.name: path for path in panels(root, 'NIH', 39)}
    if set(paths) != set(files.values()):
        raise ValueError('Unregistered NIH lane')
    lookup = first_visit(keys, linked(root))
    rows, cells, backbone = [], [], []
    for (batch, lane), filename in files.items():
        group_keys = lookup.pop((batch, lane), {})
        with h5py.File(paths[filename]) as source:
            group = source['matrix']
            names = group['features/name'][:].astype(str)
            columns = marker_indices(names)
            if (columns != expected or not np.array_equal(names, group['features/id'][:].astype(str))
                    or not np.all(group['features/feature_type'][:].astype(str)[columns] == 'Antibody Capture')):
                raise ValueError('Inconsistent NIH antibody panel')
            ids = group['barcodes'][:].astype(str)
            selected = np.flatnonzero([code in group_keys for code in ids])
            if len(selected) != len(group_keys):
                raise ValueError('Missing NIH cells')
            for code in ids[selected]:
                rows.append(group_keys.pop(code))
                cells.append(f'{batch}/{lane}/{code}')
            backbone.append(project(group, selected, columns[:20]))
    if lookup:
        raise ValueError('Unrecognized NIH lanes')
    return rows, np.asarray(cells), np.concatenate(backbone)


def describe(site, records):
    rows, ids, visible = records
    selected = select(site, rows, ids, visible)
    return dict(site=site, initial=len({row[0] for row in rows}), eligible=len(selected),
                smallest_eligible=min((s[-1] for s in selected.values()), default=None),
                group_sizes=sorted(Counter(s[1] for s in selected.values()).values()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('site', choices=['Xvir', 'NIH'])
    args = cli.parse_args()
    reader = {'Xvir': xvir, 'NIH': nih}[args.site]
    print(json.dumps(describe(args.site, reader(args.root)), indent=2))
