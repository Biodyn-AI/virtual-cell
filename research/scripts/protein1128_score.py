"""1128. Compare frozen estimates with controls, then replay every mixture explicitly."""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

from scripts.protein1128_prepare import MARKERS, PLAN, checked, read, sha, write
from scripts.protein1128_issue import compare, CONTROLS, TRAIN, LOCAL

FIELD = CONTROLS + 9 * CONTROLS * (CONTROLS - 1) // 2
TABLES = ['UPMC1', 'UPMC2', 'LaJolla1', 'Columbia1']


def aggregate(packets, primary):
    tables = {}
    for table in TABLES:
        blocks = [v for k, v in packets.items() if k.startswith(table + '_')]
        tables[table] = packets[table + '_0'] if primary else np.mean(blocks, axis=0)
    programs = {'UPMC': .5 * (tables['UPMC1'] + tables['UPMC2']),
                'LaJolla': tables['LaJolla1'], 'Columbia': tables['Columbia1']}
    return dict(UPMC1=tables['UPMC1'], UPMC2=tables['UPMC2'], **programs,
                equal_programs=np.mean(list(programs.values()), axis=0))


def direct(values, counts, n):
    """Independent midranks via sorted bounds and explicit weighted predictions."""
    truth = []
    for c in counts.T:
        ordered = np.sort(c)
        truth.append((ordered.searchsorted(c) + ordered.searchsorted(c, side='right')) / (2 * len(c)))
    ranks = np.stack(truth, axis=1)
    singles = ((values - ranks)**2).mean(axis=1)
    mixtures = []
    for k in range(1, 10):
        for a, b in combinations(values[:n], 2):
            prediction = (k*a + (10-k)*b) / 10
            mixtures.append(((prediction - ranks)**2).mean(axis=0))
    return np.vstack([singles[:n], mixtures, singles[n:]])


def summarize(labels, losses):
    means = losses.mean(axis=1)
    candidate = labels.index('fallback')
    primary = means[candidate]
    allowed = set(labels[:11] + ['source', 'local_transfer'])
    non_neural = [i for i, label in enumerate(labels[:FIELD])
                  if all(v.split()[-1] in allowed for v in label.split(' + '))]
    if len(non_neural) != 715:
        raise ValueError('Non-neural controls changed')
    strongest = int(means[:FIELD].argmin())
    rival = int(means[:CONTROLS].argmin())
    traditional = min(non_neural, key=means.__getitem__)
    rivals = {'full': strongest, 'single': rival, 'non_neural': traditional}
    for k in ['all1076', 'local1116', 'corrected1116', 'constant']:
        rivals[k] = labels.index(k)

    def gain(i):
        return 100 * (1 - primary / means[i]) if means[i] else None

    names = labels[:CONTROLS] + labels[FIELD:]
    return dict(nominated_error=primary, matches={k: dict(name=labels[i], mse=means[i], gain_pct=gain(i))
                for k, i in rivals.items()}, singles={k: means[labels.index(k)] for k in names},
                markers={labels[i]: losses[i].tolist() for i in [candidate, strongest, labels.index('local1116')]})


def score(out, pin):
    manifest = read(checked(out / 'issued.json', pin))
    checked(Path('docs/protein1128_plan.md'), PLAN)
    for name, digest in manifest['code'].items():
        checked(Path(name), digest)
    if (manifest['plan'], manifest['training'], manifest['local'], manifest['nominee']) != (
            PLAN, TRAIN, LOCAL, 'fallback'):
        raise ValueError('Changed plan, training or nominee')
    audit = read(checked(out / 'samples.json', manifest['samples']))['audit']
    packets, discrepancy = {}, 0.
    with np.load(checked(out / 'predictions.npz', manifest['predictions'])) as pred, \
            np.load(checked(out / 'hidden.npz', audit['hidden.npz'])) as hidden:
        expected = {f'{table}_{d}' for table in TABLES for d in range(audit[table]['draws'])}
        if pred.files != manifest['blocks'] or set(pred.files) != expected:
            raise ValueError('Forecast roster changed')
        for k in pred.files:
            name, draw = k.split('_')
            counts = hidden[name][int(draw)]
            methods = dict(zip(manifest['names'], pred[k], strict=True))
            labels, packets[k] = compare(methods, counts, CONTROLS)
            delta = np.max(np.abs(direct(pred[k], counts, CONTROLS) - packets[k]))
            discrepancy = max(discrepancy, float(delta))
    if discrepancy > 1e-12:
        raise ValueError('Explicit replay differs')
    file = out / 'losses.npz'
    with file.open('xb') as f:
        np.savez_compressed(f, labels=labels, **packets)
    report = dict(issued=pin, forecasts=manifest['predictions'], controls=FIELD, target_order=MARKERS[5:],
                  max_replay_error=discrepancy, losses=sha(file), samples=audit)
    for column, primary in [('first', True), ('complete', False)]:
        report[column] = {k: summarize(labels, v) for k, v in aggregate(packets, primary).items()}
    report['individual_draws'] = {k: summarize(labels, v)['matches'] for k, v in packets.items()}
    write(out / 'scores.json', report)
    for column in ('first', 'complete'):
        for name, summary in report[column].items():
            print(column, name, summary['matches']['full']['name'],
                  [round(v['gain_pct'], 4) for v in summary['matches'].values()])


if __name__ == '__main__':
    score(Path(sys.argv[1]), sys.argv[2])
