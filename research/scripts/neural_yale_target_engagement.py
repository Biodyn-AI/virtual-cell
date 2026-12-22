"""Describe target-transcript shifts in the previously scored Yale day-21 condition."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
from neural_yale_raw_audit import independent_means
from ucla_npc_score import digest


def matching_effect(treated, controls):
    own = np.diag(treated)
    # Compare each targeted gene against the identical gene in the other treatments.
    specific = own - (treated.sum(axis=0) - own) / (len(own) - 1)
    lower = (treated < own).sum(axis=0)
    ties = (treated == own).sum(axis=0) - 1
    return own - controls, specific, (lower + .5 * ties) / (len(own) - 1)


def summarize(shifts):
    summaries = {}
    for name, effects in shifts.items():
        values = np.stack(effects)
        null = .5 if name == 'rank_fraction' else 0.
        summaries[name] = dict(by_lane=values.tolist(), mean_by_lane=values.mean(axis=1).tolist(),
                               mean_held=float(values[2:].mean()), median_across_targets_held=float(np.median(values[2:].mean(0))),
                               lower_in_both_held=int(np.all(values[2:] < null, axis=0).sum()),
                               lower_in_each_of_four=int(np.all(values < null, axis=0).sum()),
                               lower_on_held_average=int((values[2:].mean(0) < null).sum()))
    return summaries


def analyze(state, raw_root, output):
    targets = json.loads((state / 'pilot/coverage.json').read_text())['eligible']
    if state.name != 'iGLUTs_D21_3182' or len(targets) != 20:
        raise ValueError('This retrospective diagnostic covers only the scored Yale day-21 population')
    names = ('versus_local_control', 'versus_other_interventions', 'rank_fraction')
    shifts = {name: [] for name in names}
    for lane in range(1, 5):
        raw_path = raw_root / f'lane-{lane}-raw.npz'
        axis_path = raw_root / f'lane-{lane}-axis.npz'
        receipt = json.loads((raw_root / f'lane-{lane}.json').read_text())['sha256']
        if any(digest(path) != receipt[path.name] for path in (raw_path, axis_path)):
            raise ValueError('Yale raw source checksum failed')
        with np.load(axis_path) as axes:
            genes = [row.split('\t')[1] for row in axes['features']]
            labels = axes['target']
        groups = [*targets, 'NT']
        selected = np.isin(labels, groups)
        means, _ = independent_means(load_npz(raw_path)[:, selected], genes, labels[selected], groups, targets)
        for name, effect in zip(names, matching_effect(means[:-1], means[-1])):
            shifts[name].append(effect)
    report = dict(study='GSE319096', state=state.name, retrospective=True, targets=targets,
                  lanes=['R1 pilot', 'R2 pilot', 'R3 held', 'R4 held'], outputs=summarize(shifts))
    output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('state', 'raw_root', 'output'):
        parser.add_argument(name, type=Path)
    analyze(**vars(parser.parse_args()))
