"""One-field, source-only two-hour split pilot using the human T98G masks."""
from collections import Counter
import io
import json
from pathlib import Path
import struct
import sys
from zipfile import ZipFile

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import tifffile

from scripts import division1058_projection as source

PLAN = '4d64861110c5fb147bbb2a1776845e4f2daa15c5427a08c52875abbc39fd500f'
ZIP = '1b80d50f61efca6729af4ef691adab77d06c358fbda7a73744eb4e9b252abd6c'
ROOT = 'T98G_electrotaxis/T98G_human/T98G_sample'
COLS = [13, 17, 19, 21, 23, 24, 25, 26, 29]


def verify_clock(relative, absolute):
    delta = np.diff(relative)
    error = abs(np.diff(absolute) - delta)
    if len(delta) != 36 or not np.all(abs(delta - 600) <= 5) or not np.all(error < .1):
        raise ValueError('Missing or inconsistent physical clock')
    return dict(duration_seconds=relative[-1]-relative[0], min_seconds=delta.min(),
                max_seconds=delta.max(), absolute_disagreement_seconds=error.max())


def clock(archive):
    # Nikon stores relative milliseconds and an absolute day count in the same private tag.
    times = []
    for frame in range(1, 38):
        name = ROOT + f'/20180101ef002xy01t{frame:02d}.tif'
        with tifffile.TiffFile(io.BytesIO(archive.read(name))) as im:
            tag = im.pages[0].tags[65331].value
            stamps = []
            for token in ('dTimeMSec', 'dTimeAbsolute'):
                suffix = tag.split((token + '\x00').encode('utf-16-le'))[1]
                stamps.append(struct.unpack('<d', suffix[:8])[0])
            times.append(stamps)
    relative, absolute = np.array(times).T
    return verify_clock(relative / 1000, (absolute - absolute[0]) * 86400)


def geometry(archive, t):
    def mask(stem):
        return tifffile.imread(io.BytesIO(archive.read(ROOT + f'_GT/{stem}{t:03d}.tif')))
    tracks = mask('TRA/mask')
    segments = mask('SEG/man_seg')
    if not np.array_equal(tracks > 0, segments > 0):
        raise ValueError('Geometric support mismatch')
    y, x = np.nonzero(tracks)
    labels = tracks[y, x]
    n = np.bincount(labels)
    xx, yy = np.bincount(labels, x), np.bincount(labels, y)
    return {int(i): np.array([xx[i]/n[i], yy[i]/n[i], np.log(n[i])]) for i in np.flatnonzero(n)}


def features(history):
    if len(history) != 13:
        raise ValueError('Need two hours up to and including decision')
    ids = sorted(set.intersection(*(set(frame) for frame in history)))
    center = np.median([r[2] for r in history[-1].values()])
    series = np.array([[frame[i] for frame in history[::-3]] for i in ids])
    area = series[:, :, 2]
    xy = series[:, :, :2] / np.exp(.5 * center)
    speeds = np.linalg.norm(np.diff(xy, axis=1), axis=2)
    span = np.linalg.norm(xy[:, 0] - xy[:, -1], axis=1)
    return ids, np.column_stack([area[:, 0] - center, area[:, 0] - area[:, 1], area[:, 0] - area[:, -1],
        area[:, 0] - area.max(1), speeds[:, 0], speeds[:, 1:].mean(1), span, np.ptp(area[:, 1:], axis=1),
        span / np.maximum(1e-8, speeds.sum(1))])


def outcomes(lineage, masks, keys):
    rows = {i: (start, stop, parent) for i, start, stop, parent in lineage}
    if len(rows) != len(lineage) or set(rows) != set.union(*masks):
        raise ValueError('Track roster mismatch')
    children = Counter()
    for i, (start, stop, parent) in rows.items():
        if [t for t, frame in enumerate(masks) if i in frame] != list(range(start, stop + 1)):
            raise ValueError('Track record disagrees with masks')
        if parent:
            if parent not in rows or rows[parent][1] + 1 != start:
                raise ValueError('Nonadjacent or missing parent')
            children[parent] += 1
    if any(n != 2 for n in children.values()):
        raise ValueError('Ambiguous daughter links')
    y = np.array([int(i in children and t < rows[i][1] + 1 <= t+12) for t, i in keys])
    lost = sum(i not in children and rows[i][1] < t+12 for t, i in keys)
    return y, lost, len(children)


def historical():
    inputs, lag, weights, info = [], [], [], {}
    for site, weight, half in [('Clemson20', .25, 2), ('Clemson10', .25, 2), ('Granada', .5, 1)]:
        path = f'2026-12-14-division-live-history/{site}/pilot.npz'
        pin = source.source(site)[path]
        with np.load(source.checked(source.old.b.BASE / path, pin)) as f:
            raw = f['x']
            keep = np.isin(raw[:, 0], np.arange(24, 48, 2))
            x, dt = raw[keep][:, COLS], f['lag'][keep]
        inputs.append(x)
        lag.append(np.where(dt > 0, 1 + (dt > half), 0))
        weights.append(np.full(len(dt), weight / len(dt)))
        info[site] = dict(rows=len(dt), events=int((dt > 0).sum()), sha256=pin)
    return np.vstack(inputs), np.concatenate(lag), np.concatenate(weights) * sum(map(len, lag)), info


def fit(query):
    x, lag, w, info = historical()
    print(info, flush=True)
    y = lag > 0
    def boost(keep, target):
        model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, min_samples_leaf=64,
            l2_regularization=1., learning_rate=.06, random_state=1120, early_stopping=False)
        return model.fit(x[keep], target[keep], sample_weight=w[keep]).predict_proba(query)[:, 1]
    first = boost(lag >= 0, lag == 1)
    second = boost(lag != 1, lag == 2)
    phase = first + (1 - first) * second
    direct = boost(lag >= 0, y)
    scaler = StandardScaler().fit(x, sample_weight=w)
    logit = LogisticRegression(max_iter=500).fit(scaler.transform(x), y, sample_weight=w)
    rates = {k: v['events']/v['rows'] for k, v in info.items()}
    predictions = {'zero': np.zeros(len(query)), 'source': np.full(len(query), np.average(y, weights=w)),
                   'clemson': np.full(len(query), .5 * (rates['Clemson10'] + rates['Clemson20'])),
                   'granada': np.full(len(query), rates['Granada']),
                   'logistic': logit.predict_proba(scaler.transform(query))[:, 1], 'phase': phase, 'direct': direct}
    for name, cls in [('extra', ExtraTreesClassifier), ('forest', RandomForestClassifier)]:
        model = cls(n_estimators=64, min_samples_leaf=64, random_state=1120, n_jobs=1)
        predictions[name] = model.fit(x, y, sample_weight=w).predict_proba(query)[:, 1]
        print('fit', name, flush=True)
    predictions['transfer'] = .6 * phase + .25 * direct + .15 * predictions['extra']
    return np.column_stack(list(predictions.values())), list(predictions), info


def issue(archive, folder):
    times = clock(archive)
    keys, queries, roster = [], [], {}
    for t in (12, 24):
        frames = [geometry(archive, i) for i in range(t - 12, t + 1)]
        ids, x = features(frames)
        keys.extend((t, i) for i in ids)
        queries.append(x)
        roster[str(t)] = dict(observed=len(frames[-1]), eligible=len(ids))
    print(times, roster, flush=True)
    pred, names, training = fit(np.vstack(queries))
    path = folder / 'predictions.npz'
    with path.open('xb') as f:
        np.savez(f, keys=keys, x=np.vstack(queries), predictions=pred, names=names)
    manifest = dict(plan=PLAN, archive=ZIP, code=source.digest(Path(__file__)), clock=times,
                    roster=roster, historical=training, predictions=source.digest(path))
    with (folder / 'issued.json').open('x') as f:
        json.dump(manifest, f, indent=2)


if __name__ == '__main__':
    source.checked(Path('docs/division1120_plan.md'), PLAN)
    with ZipFile(source.checked(Path(sys.argv[1]), ZIP)) as archive:
        issue(archive, Path(sys.argv[2]))
