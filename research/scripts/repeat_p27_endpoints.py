"""Measure assigned total-p27 cells after verifying their required input or prediction freeze."""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
import tifffile

from repeat_p21_cambridge_score import missing_pixel_bytes, recover_short_frame
from repeat_p21_cambridge_source import fetch
from repeat_p27_source import sources
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def selected_table(stream, ids, stain='p27'):
    """Do not convert p27 values for any row outside the requested physical identifiers."""
    reader = csv.reader(stream)
    header = next(reader)
    columns = [header.index(k) for k in ('', 'cellline', 'WellID', 'condition')]
    target, area = (header.index(k) for k in ('Int_Intg_'+stain+'_nuc', 'AreaShape_Area_nuc'))
    indices = {name: index for index, name in enumerate(ids)}
    observed = np.full(len(ids), np.nan)
    seen = set()
    for row in reader:
        ident, line, well, condition = (row[i] for i in columns)
        key = f'{line}/{well}/{ident}'
        if condition != 'control' or key not in indices:
            continue
        if key in seen:
            raise ValueError(f'Duplicate physical measurement {key}')
        seen.add(key)
        if row[target] and row[area] and float(row[area]) > 0:
            observed[indices[key]] = float(row[target]) / float(row[area])
    if len(seen) != len(ids):
        raise ValueError('The deposited cell identities changed')
    return observed


def selected_pixels(labels, signal, objects):
    if labels.shape != signal.shape:
        raise ValueError('Incompatible mask and p27 image geometries')
    boxes = ndimage.find_objects(labels)
    observed = []
    for obj in objects:
        if not (1 <= obj <= len(boxes)) or boxes[obj - 1] is None:
            raise ValueError(f'Missing native nucleus {obj}')
        region = boxes[obj - 1]
        observed.append(signal[region][labels[region] == obj].mean())
    return np.asarray(observed)


def image_jobs(folder, geometry, fields, stain='p27'):
    jobs = []
    for plate, group in geometry['plates'].items():
        for field in group['fields']:
            well, index = field['well'], field['field']
            key = f"{field['line']}/{plate}/{well}/{index}"
            rows = np.flatnonzero(fields == key)
            if len(rows):
                name = field['channels']['3']['file']
                jobs.append((key, rows, folder / 'endpoint_images' / plate / name, stain + '/' + plate + '/' + name,
                             folder / 'masks' / f'{plate}_{well}_{index}.npz'))
    return jobs


def fetch_images(jobs):
    def retrieve(job):
        fetch(job[2], job[3])
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(retrieve, jobs))


def prefetch(folder, role, stain='p27'):
    # Transfer immutable optical bytes outside the shared numerical slot after the source cut.
    stage = {'calibration':'source', 'held':'issue'}[role]
    proof = json.loads((folder / (stage + '_restore.json')).read_text())
    path = folder / 'cambridge_roster.npz'
    if proof['rosters']['cambridge'] != digest(path):
        raise ValueError('Different locked optical population')
    with np.load(path) as b:
        fields = b['fields'][b['role'] == role]
    geometry = json.loads((folder / 'field_geometry.json').read_text())
    fetch_images(image_jobs(folder, geometry, fields, stain))


def read(folder, site, role, stain='p27'):
    if role not in ('calibration', 'held') or site not in ('unc', 'cambridge'):
        raise ValueError('Unknown study or role')
    dependency = 'source' if role == 'calibration' else 'issue'
    witness = json.loads((folder / (dependency + '_restore.json')).read_text())
    roster = folder / (site + '_roster.npz')
    meta = json.loads(roster.with_suffix('.json').read_text())
    if meta['output'] != digest(roster) or witness['rosters'][site] != meta['output']:
        raise ValueError('Different locked input population')
    if role == 'held' and witness['issue_manifest'] != digest(folder / 'issue_manifest.json'):
        raise ValueError('The locked predictions have changed')
    with np.load(roster) as b:
        keep = b['role'] == role
        ids, fields = b['ids'][keep], b['fields'][keep]
    details = {}
    if site == 'unc':
        path = sources(folder) / 'p21_new_acquisitions/pdac_control.csv'
        if digest(path) != meta['source']:
            raise ValueError('Different original pancreatic study')
        with path.open(newline='') as stream:
            observed = selected_table(stream, ids, stain)
    else:
        geometry = json.loads((folder / 'field_geometry.json').read_text())
        observed = np.full(len(ids), np.nan)
        jobs = image_jobs(folder, geometry, fields, stain)
        fetch_images(jobs)
        for key, rows, path, relative, mask in jobs:
            if digest(mask) != meta['coverage'][key]['mask']:
                raise ValueError('Different physical nucleus mask')
            checks = recover_short_frame(path, relative) if missing_pixel_bytes(path) else None
            missing = missing_pixel_bytes(path)
            details[key] = dict(file=path.name, sha256=digest(path), missing_pixel_bytes=missing, checks=checks)
            if not missing:
                with np.load(mask) as native:
                    observed[rows] = selected_pixels(native['labels'], tifffile.imread(path),
                                                      [int(id_.rsplit('/', 1)[1]) for id_ in ids[rows]])
    path = folder / (site + '_' + role + '.npz')
    save_npz(path, dict(ids=ids, observed=observed))
    save_json(path.with_suffix('.json'), dict(output=digest(path), roster=digest(roster), input_source=meta['source'],
              release=witness['release_sha256'], selected=len(ids), finite=int(np.isfinite(observed).sum()),
              role=role, images=details, query_measured=0 if role == 'calibration' else len(ids)))


if __name__ == '__main__':
    if sys.argv[2] == 'prefetch':
        prefetch(Path(sys.argv[1]), sys.argv[3], *sys.argv[4:])
    else:
        read(Path(sys.argv[1]), sys.argv[2], sys.argv[3], *sys.argv[4:])
