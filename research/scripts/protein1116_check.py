"""Post-score diagnostics of the pre-issued protein field. No additional fitting."""
import json
from pathlib import Path
import sys

import numpy as np

from scripts.five_expected_rank_run import checked, read
from scripts.protein1116_prepare import STUDIES


def selector(names, allowed):
    """Include a pair only when both of its components are in the allowed family."""
    kept = []
    for i, label in enumerate(names):
        components = {component.split()[-1] for component in label.split(' + ')}
        if components <= allowed:
            kept.append(i)
    return kept


def gains(names, rows, subset, nominee):
    def advantage(average):
        return 100 * (1 - average[nominee] / average[subset].min())
    pooled = rows.mean(axis=0)
    best = subset[np.argmin(pooled[subset])]
    omitted = [advantage(np.delete(rows, i, axis=0).mean(axis=0)) for i in range(len(rows))]
    return dict(best=names[best], best_error=pooled[best], gain=advantage(pooled),
                omission_range=[min(omitted), max(omitted)])


def diagnose(folder):
    digest = read(Path('results/protein1116_scores.json'))['loss_digest']
    with np.load(checked(folder / 'losses.npz', digest)) as saved:
        names = saved['labels'].tolist()
        packet = {key: saved[key] for key in saved.files if key != 'labels'}
    if names[-2:] != ['corrected1116', 'local1116'] or len(packet) != 24:
        raise ValueError('Expected four complete non-overlapping draws')
    local = set(names[:11])
    without_net = local | {'source', 'local_transfer'}
    fields = dict(local=selector(names, local), nonneural=selector(names, without_net),
                  all1076=[names.index('all1076')], all_controls=list(range(len(names) - 2)))
    if [len(f) for f in fields.values()] != [506, 715, 1, 1558]:
        raise ValueError('Changed controls')
    report = {}
    for site in [*STUDIES, 'equal_programs']:
        by_capture = {}
        for key, losses in packet.items():
            capture, draw = key.split('_')
            if site == 'equal_programs' or capture.startswith(site):
                by_capture.setdefault(capture, {})[int(draw)] = losses
        draws = np.array([[v[i] for i in range(4)] for v in by_capture.values()])
        site_report = {}
        for index in (-2, -1):
            summary = {}
            for i, label in enumerate(['first', 'repeat1', 'repeat2', 'repeat3', 'four_draw_average']):
                selected = draws[:, i] if i < 4 else draws.mean(axis=1)
                # Omissions inside equal_programs drop a whole site, never just one of six captures.
                if site == 'equal_programs':
                    selected = selected.reshape(2, 3, *selected.shape[1:]).mean(axis=1)
                summary[label] = {k: gains(names, selected.mean(axis=2), ids, index)
                                  for k, ids in fields.items()}
            markers = draws.mean(axis=(0, 1))
            site_report[names[index]] = dict(gains=summary, four_draw_marker_gain_vs_all1076=(
                100 * (1 - markers[index] / markers[names.index('all1076')])).tolist())
        report[site] = site_report
    return report


if __name__ == '__main__':
    print(json.dumps(diagnose(Path(sys.argv[1])), indent=2, allow_nan=False))
