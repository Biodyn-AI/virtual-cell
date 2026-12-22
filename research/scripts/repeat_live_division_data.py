"""Convert the fixed 72-hour observation panels without exposing later labels to fitting."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from xml.parsers.expat import ParserCreate

import numpy as np
import orjson

from scripts.repeat_live_division import feature_names, make_panel


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clemson(path, *, hours=72, expanded=False):
    spots, links, specification = [], [], {}
    ids = set()
    def record(name, row):
        if name == 'Spot' and int(row['FRAME']) <= hours*4:
            key = int(row['ID'])
            area = float(row['AREA'])
            shape = float(row['ELLIPSE_ASPECTRATIO'])
            if not np.isfinite((area, shape)).all() or min(area, shape) <= 0:
                return
            spots.append((int(row['FRAME']), key, float(row['POSITION_X']),
                          float(row['POSITION_Y']), area, shape))
            ids.add(key)
        elif name == 'Edge':
            a, b = int(row['SPOT_SOURCE_ID']), int(row['SPOT_TARGET_ID'])
            if a in ids and b in ids:
                links.append((a, b))
        elif name == 'ImageData':
            specification.update(row)
    parser = ParserCreate()
    parser.StartElementHandler = record
    with path.open('rb') as stream:
        parser.ParseFile(stream)
    assert int(specification['nframes']) > hours*4
    width, height = (int(specification[k]) for k in ('width', 'height'))
    return make_panel(spots, links, 4, hours*4, width, height, -1, expanded=expanded)


def granada_annotations(stream, start):
    """Stream complete cell records without retaining retrospective timing fields."""
    stream.seek(start)
    carry = b""
    while block := stream.read(1024 * 1024):
        chunk = carry + block
        end = chunk.rfind(b'}, {')
        if end < 0:
            carry = chunk
            continue
        yield from orjson.loads(b'[' + chunk[:end + 1] + b']')
        carry = chunk[end + 3:]
    yield from orjson.loads(b'[' + carry.rstrip()[:-1])


def granada(path, *, hours=72, expanded=False):
    fields = defaultdict(list)
    with path.open("rb") as stream:
        header = stream.read(12_000_000)
        boundary = b', "annotations": ['
        offset = header.index(boundary)
        meta = orjson.loads(header[:offset] + b'}')
        videos = {v['id']:v for v in meta['videos']}
        frames = defaultdict(dict)
        for row in meta['images']:
            frames[row['video_id']][row['frame_id']] = row['id']
        origins = {k:min(times) for k,times in frames.items()}
        for video, times in frames.items():
            assert set(range(origins[video], origins[video] + hours*2+1)).issubset(times)
        for ann in granada_annotations(stream, offset + len(boundary)):
            video = ann['video_id']
            t = ann['time_step'] - origins[video]
            if t > hours*2 or ann['category_id'] != 1:
                continue
            assert frames[video][ann['time_step']] == ann['image_id']
            w, h = ann['bbox'][2:]
            if min(w, h, ann['area']) <= 0:
                continue
            x, y = ann['centroid']
            fields[video].append((t, ann['id'], ann['cell_id'], ann['parent_label'],
                                  1024*x, 1024*y, ann['area'], max(w, h)/min(w, h)))
    print("Source roster, annotated videos, missing IDs", len(videos), len(fields), set(videos) - set(fields), flush=True)
    for video in sorted(fields):
        rows = fields.pop(video)
        # Reconstruct only links in adjacent frames. Never use time_of_division,
        # time_of_death, first_frame or the number of cells in a completed recording.
        links, spots, seen = [], [], set()
        keys = {(t, cell):key for t, key, cell, *_ in rows}
        if len(keys) != len(rows):
            raise ValueError(f"Ambiguous cell identification in video {video}")
        for t, key, cell, parent, x, y, area, shape in sorted(rows):
            previous = keys.get((t-1, cell))
            if previous is None and cell not in seen and parent is not None:
                previous = keys.get((t-1, parent))
            if previous is not None:
                links.append((previous, key))
            seen.add(cell)
            spots.append((t, key, x, y, area, shape))
        dose = {None:-1, 'Control':0, 'Low':1, 'Medium':2, 'High':3}[videos[video]['dose']]
        yield video, make_panel(spots, links, 2, hours*2, 1024, 1024, dose, expanded=expanded)


def save_panel(root, name, panels):
    dest = root/name
    dest.mkdir(exist_ok=True)
    partial = []
    for field, rows in panels:
        x = np.asarray([row['x'] for row in rows], dtype=np.float32)
        assert x.shape == (len(rows), len(feature_names)) and np.isfinite(x).all()
        partial.append((x, np.full(len(rows), field, dtype=np.int16),
                        np.array([row['key'] for row in rows]), np.array([row['status'] for row in rows], dtype=np.int8)))
    values, field, key, lag = (np.concatenate(blocks) for blocks in zip(*partial))
    train = values[:,0] <= 46
    test = values[:,0] >= 48
    assert np.all((values[test,0] % 2) == 0)
    np.savez_compressed(dest/'pilot.npz', x=values[train], field=field[train], key=key[train], lag=lag[train])
    np.savez_compressed(dest/'query.npz', x=values[test], field=field[test], key=key[test])
    np.savez_compressed(dest/'later.npz', field=field[test], key=key[test], lag=lag[test])
    print(name, "early opportunities", train.sum(), "early divisions in horizon", (lag[train]>0).sum(),
          "query count", test.sum(), "fields", len(np.unique(field[test])), flush=True)
    return {f:sha(dest/f) for f in ('pilot.npz', 'query.npz', 'later.npz')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('site', choices=['granada','clemson'])
    args = parser.parse_args()
    base = args.root
    receipts = {}
    if args.site == 'clemson':
        sources = json.loads((base/'LFCT_other_physical_sources.json').read_text())
        verify = {row['metadata']['ImageData']['filename'].split('.')[0]:row['sha256']
                  for row in sources if row['line']=='mdamb'}
        for name, ids in [('Clemson20',[1, 2, 3, 4, 5, 6]), ('Clemson10',[10, 11, 12, 13, 15, 18, 19])]:
            files = {i:base/'raw'/f'mdamb_FLD_{i}.xml' for i in ids}
            assert all(sha(path)==verify[f'FLD_{i}'] for i,path in files.items())
            receipts[name] = save_panel(base, name, ((i,clemson(path)) for i,path in files.items()))
        receipts['source_manifest'] = sha(base/'LFCT_other_physical_sources.json')
    else:
        source = base/'raw'/'transient.json'
        receipts['Granada'] = save_panel(base,'Granada',granada(source))
        receipts['archive'] = sha(source)
    (base/(args.site+'_panels.json')).write_text(json.dumps(receipts,indent=2)+'\n')
