"""Score only frozen 1116 estimates, including the complete registered blend field."""
import json
from pathlib import Path
import sys

import numpy as np

from scripts.five_expected_rank_run import checked, read
from scripts.protein1107 import MARKERS, sha
from scripts.protein1116_prepare import PLAN, STUDIES
from scripts.repeat_percentile_score import percentile


def field(names, pred, counts):
    if names[-1] != 'corrected1116' or pred.shape != (len(names), len(counts), 6):
        raise ValueError('Changed candidate or outcome dimension')
    errors = (pred - percentile(counts)).transpose(2, 0, 1)
    gram = errors @ errors.transpose(0, 2, 1) / len(counts)
    single = gram.diagonal(axis1=1, axis2=2).T
    # Expanding every pair per cell is equivalent but memory-intensive.
    left, right = np.triu_indices(len(names) - 1, 1)
    labels = names[:-1].copy()
    losses = [single[:-1]]
    for k in range(1, 10):
        w = k / 10
        labels.extend(f'{k}0% {names[i]} + {10-k}0% {names[j]}' for i, j in zip(left, right))
        losses.append(w*w*single[left] + (1-w)**2*single[right] + 2*w*(1-w)*gram[:, left, right].T)
    return [*labels, names[-1]], np.vstack([*losses, single[-1:]])


def gain(candidate, rival):
    return float(100 * (1 - candidate / rival)) if rival else None


def summarize(names, losses):
    per_capture = losses.mean(axis=2)
    pooled = per_capture.mean(axis=0)
    winner = pooled[:-1].argmin()
    omission = []
    for dropped in range(len(per_capture)):
        if len(per_capture) > 1:
            kept = np.delete(per_capture, dropped, axis=0).mean(axis=0)
            omission.append(gain(kept[-1], kept[:-1].min()))
    direct = [i for i, name in enumerate(names[:-1]) if '%' not in name]
    best_direct = min(direct, key=pooled.__getitem__)
    report = dict(best=names[winner], best_error=pooled[winner], candidate_error=pooled[-1],
                  gain_vs_best=gain(pooled[-1], pooled[winner]), best_single=names[best_direct],
                  gain_vs_single=gain(pooled[-1], pooled[best_direct]),
                  singles={names[i]: pooled[i] for i in direct}, captures=len(per_capture),
                  omission_gain_range=[min(omission), max(omission)] if omission else None)
    if 'all1076' in names:
        j = names.index('all1076')
        report['gain_vs_all1076'] = gain(pooled[-1], pooled[j])
        report['by_marker'] = {name: losses.mean(0)[i].tolist() for i, name in
                               [(-1, names[-1]), (j, 'all1076'), (winner, names[winner])]}
    return report


def score(out, local_pin):
    local = read(checked(out / 'local.json', local_pin))
    issued = read(checked(out / 'issued.json', local['issued']))
    if issued['plan'] != PLAN or issued['code'] != sha(Path('scripts/protein1116.py')):
        raise ValueError('Prediction code or plan changed')
    audit = read(checked(out / 'samples.json', issued['samples']))['audit']
    packets = {}
    with np.load(checked(out / 'local.npz', local['local'])) as secondary, \
            np.load(checked(out / 'predictions.npz', issued['predictions'])) as pred, \
            np.load(checked(out / 'hidden.npz', audit['hidden.npz'])) as hidden:
        if pred.files != issued['blocks']:
            raise ValueError('Forecast roster changed')
        for key in pred.files:
            capture, draw = key.split('_')
            counts = hidden[capture][int(draw)]
            labels, losses = field(issued['names'], pred[key], counts)
            additional = ((secondary[key] - percentile(counts))**2).mean(axis=0)
            packets[key] = np.vstack([losses, additional])
    combined = labels + ['local1116']

    def compare(losses):
        return dict(nominated=summarize(labels, losses[:, :-1]), secondary=summarize(combined, losses))

    reports = []
    for draw in range(4):
        summary, means = {}, []
        for site in STUDIES:
            keys = [k for k in packets if k.startswith(site) and k.endswith('_' + str(draw))]
            if keys:
                losses = np.stack([packets[k] for k in keys])
                summary[site] = compare(losses)
                if len(keys) >= 2:
                    means.append(losses.mean(axis=0))
        if len(means) == len(STUDIES):
            summary['equal_programs'] = compare(np.stack(means))
        reports.append(summary)
    with (out / 'losses.npz').open('xb') as f:
        np.savez_compressed(f, labels=combined, **packets)
    return dict(issued=local['issued'], secondary_issued=local_pin, captures=audit, rivals=len(labels) - 1,
                loss_digest=sha(out / 'losses.npz'), target_order=MARKERS[5:],
                primary=reports[0], nonoverlapping_draws=reports[1:])


if __name__ == '__main__':
    print(json.dumps(score(Path(sys.argv[1]), sys.argv[2]), indent=2, allow_nan=False))
