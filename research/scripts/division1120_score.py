"""Read the T98G parent links only after checking the prediction digest."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from scripts import division1120 as model


def scores(pred, names, y):
    if names[-1] != 'transfer' or np.any((pred < 0) | (pred > 1)) or not np.isfinite(pred).all():
        raise ValueError('Forecast roster or range')
    def brier(p):
        return float(np.mean((p-y)**2))
    individual = {name: brier(column) for name, column in zip(names, pred.T, strict=True)}
    rivals = {name: individual[name] for name in names[:-1]}
    for a, b in combinations(range(len(names) - 1), 2):
        for k in range(1, 10):
            rivals[f'{k}0% {names[a]} + {10-k}0% {names[b]}'] = brier((k*pred[:, a]+(10-k)*pred[:, b])/10)
    best = min(rivals, key=rivals.get)
    return dict(rows=len(y), splits=int(y.sum()), alternatives=len(rivals), best=best,
                best_brier=rivals[best], transfer_brier=individual['transfer'], individuals=individual)


def feasibility(lineage, masks, keys):
    """Audit the original risk set without imputing a gap or repairing an event."""
    rows = {i: (start, stop, parent) for i, start, stop, parent in lineage}
    spans = {i: [t for t, frame in enumerate(masks) if i in frame] for i in rows}
    if len(rows) != len(lineage) or set(rows) != set.union(*masks):
        raise ValueError('Track roster mismatch')
    if any((spans[i][0], spans[i][-1]) != (s, e) for i, (s, e, _) in rows.items()):
        raise ValueError('Start or stop mismatch')
    missing = [e - s + 1 - len(spans[i]) for i, (s, e, _) in rows.items()]
    parents = Counter(p for i, s, e, p in lineage if p)
    if any(p and (p not in rows or rows[p][1]+1 != s) for i, s, e, p in lineage):
        raise ValueError('Nonadjacent parent')
    splits = {i: rows[i][1] + 1 for i, n in parents.items() if n == 2}
    eligibility = {}
    for t in (12, 24):
        live = {i for time, i in keys if time == t}
        events = {i for i, onset in splits.items() if t < onset <= t + 12}
        eligibility[str(t)] = dict(rows=len(live), all_binary_splits=len(events),
                                   nominal_binary_splits=len(live & events))
    return dict(tracks=len(rows), gapped_tracks=sum(n > 0 for n in missing),
                internal_missing_frames=sum(missing), nonbinary_parents=len(parents)-len(splits),
                binary_links=len(splits), linked_parent_spans_frames=sorted(len(spans[i]) for i in splits),
                eligibility=eligibility, at_risk_tracks=len(set(i for t, i in keys)))


def evaluate(path, folder):
    digest = model.source.digest(Path('results/division1120_issued.json'))
    manifest = json.loads(model.source.checked(folder/'issued.json', digest).read_bytes())
    model.source.checked(Path('scripts/division1120.py'), manifest['code'])
    model.source.checked(Path('docs/division1120_plan.md'), manifest['plan'])
    with np.load(model.source.checked(folder/'predictions.npz', manifest['predictions'])) as f:
        keys, pred, names = f['keys'], f['predictions'], f['names'].tolist()
    with ZipFile(model.source.checked(path, manifest['archive'])) as archive:
        masks = [set(model.geometry(archive, t)) for t in range(37)]
        links = archive.read(model.ROOT + '_GT/TRA/man_track.txt').decode('utf-8-sig')
        lineage = [tuple(map(int, row.split())) for row in links.splitlines() if row.strip()]
    roster = [(t, j) for t in (12, 24) for j in sorted(set.intersection(*masks[t-12:t+1]))]
    np.testing.assert_array_equal(keys, roster)
    audit = feasibility(lineage, masks, roster)
    if audit['gapped_tracks'] or audit['nonbinary_parents']:
        return dict(issued=digest, scored=False, reason='Noncontiguous tracks or nonbinary links', audit=audit)
    y, lost, splits = model.outcomes(lineage, masks, roster)
    report = dict(issued=digest, tracks=len(lineage), full_movie_splits=splits,
                  rows=len(y), at_risk_tracks=len(set(keys[:, 1])), recorded_exits=lost,
                  eligible_splits=int(y.sum()))
    if y.any():
        report['combined'] = scores(pred, names, y)
        for t in (12, 24):
            keep = keys[:, 0] == t
            report[f'hour{t//6}'] = scores(pred[keep], names, y[keep])
    return report


if __name__ == '__main__':
    print(json.dumps(evaluate(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
