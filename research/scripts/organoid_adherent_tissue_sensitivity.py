"""Reweight frozen per-donor MAEs by tissue for the primary adherent organoid cohort."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def donor_tissues(rows, screen_ids):
    primary = [row for row in rows if row['primary'].lower() == 'true']
    by_screen = {row['ScreenID']: row for row in primary}
    if len(by_screen) != len(primary) or len(screen_ids) != len(primary) or set(screen_ids) != set(by_screen):
        raise ValueError('Primary roster and scored screen IDs differ or repeat')
    donors = {row['PatientID'] for row in primary}
    if '' in donors or len(donors) != len(primary):
        raise ValueError('Each scored screen must represent a distinct donor')
    return np.array([by_screen[screen]['tissue'] for screen in screen_ids])


def compositions(tissues):
    labels, inverse, counts = np.unique(tissues, return_inverse=True, return_counts=True)
    if len(labels) < 2:
        raise ValueError('Multiple tissues are needed for a leave-one-tissue-out comparison')
    weights = {'donor_weighted': np.ones(len(tissues)) / len(tissues),
               'equal_tissues': 1 / (len(labels) * counts[inverse])}
    for label, count in zip(labels, counts):
        chosen = tissues == label
        weights['omit ' + label] = (~chosen) / (len(tissues) - count)
        weights['only ' + label] = chosen / count
    return weights


def compare(names, errors, weights):
    mae = dict(zip(names, errors @ weights))
    anchor = mae['anchored_433']
    rival = min((name for name in names if name != 'anchored_433'), key=lambda name: (mae[name], name))
    report = dict(donors=int(np.count_nonzero(weights)), anchor_mae=float(anchor),
                  anchor_rank=1 + sum(int(value < anchor - 1e-12) for value in mae.values()),
                  strongest_rival=rival, gain_over_rival=float(mae[rival] - anchor),
                  gain_over_static=float(mae['static_433'] - anchor))
    # The raw exposure-excluded refit is a training adaptation. The released, unmodified TrPLet is separate.
    adapted = [name for name in names if 'trplet' in name and name != 'raw_trplet']
    if adapted:
        best = min(adapted, key=lambda name: (mae[name], name))
        report.update(best_adapted_trplet=best, gain_over_adapted_trplet=float(mae[best] - anchor),
                      gain_over_fixed_adapted_trplet=float(mae['affine40_clean_trplet'] - anchor))
    return report


def analyze(scores, roster, output):
    score_bytes = scores.read_bytes()
    if scores.suffix == '.gz':
        score_bytes = gzip.decompress(score_bytes)
    frozen = json.loads(score_bytes)
    with roster.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    report = dict(score_json_sha256=hashlib.sha256(score_bytes).hexdigest(),
                  roster_sha256=hashlib.sha256(roster.read_bytes()).hexdigest(), panels={})
    for key in ('shared_primary', 'project_primary'):
        panel = frozen[key]
        tissues = donor_tissues(rows, panel['screen_ids'])
        weights = compositions(tissues)
        names = list(panel['methods'])
        errors = np.array([panel['methods'][name]['per_group_mae'] for name in names])
        if errors.shape != (len(names), len(tissues)) or not np.isfinite(errors).all():
            raise ValueError('Frozen per-screen errors must cover every primary donor')
        np.testing.assert_allclose(errors.mean(1), [panel['methods'][name]['mae'] for name in names],
                                   atol=1e-12, rtol=0)
        counts = {name: int((tissues == name).sum()) for name in sorted(set(tissues))}
        if counts != panel['tissue_counts']:
            raise ValueError('Score metadata and ID-mapped tissue counts differ')
        report['panels'][key] = dict(genes=panel['genes'], methods=len(names), tissue_counts=counts,
                                     comparisons={k: compare(names, errors, v) for k, v in weights.items()})
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scores', 'roster', 'output'):
        parser.add_argument(name, type=Path)
    analyze(**vars(parser.parse_args()))
