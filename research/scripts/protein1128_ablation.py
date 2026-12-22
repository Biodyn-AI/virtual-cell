"""Post hoc. Disable attention at inference and test sensitivity to one omitted site."""
from pathlib import Path
import sys
import numpy as np

from scripts.protein1128_prepare import checked, read, write, STUDIES
from scripts.protein1128_score import aggregate, FIELD
from scripts.protein1128_secondary import ISSUED
from scripts.repeat_percentile_score import percentile


def ablate(methods):
    total = .5 * methods['local1116'] + .25 * (methods['attention'] + methods['rehearsal'])
    np.testing.assert_allclose(total, methods['fallback'], atol=1e-14)
    return .5 * methods['local1116'] + .25 * (methods['base1128'] + methods['tuned1128'])


def evaluate(out):
    manifest = read(checked(out / 'issued.json', ISSUED))
    audit = read(checked(out / 'samples.json', manifest['samples']))['audit']
    scores = read(checked(out / 'scores.json',
                          '16812cb34d378597b0cf311505f77ad3782e3cb0192d1ad3ca804db53c088464'))
    errors = {}
    with np.load(checked(out / 'predictions.npz', manifest['predictions'])) as pred, \
            np.load(checked(out / 'hidden.npz', audit['hidden.npz'])) as hidden, \
            np.load(checked(out / 'losses.npz', scores['losses'])) as losses:
        idx = losses['labels'].tolist().index('fallback')
        for k in pred.files:
            table, draw = k.split('_')
            no_attention = ablate(dict(zip(manifest['names'], pred[k], strict=True)))
            mse = np.mean((no_attention - percentile(hidden[table][int(draw)]))**2)
            errors[k] = np.r_[losses[k][:FIELD].mean(axis=1), losses[k][idx].mean(), mse]
    details = {}
    for key, primary in [('first', True), ('complete', False)]:
        summary = aggregate(errors, primary)
        gain = {site: 100 * (1 - v[-2] / v[-1]) for site, v in summary.items()}
        omitted = {}
        for excluded in STUDIES:
            rest = np.mean([summary[s] for s in STUDIES if s != excluded], axis=0)
            omitted[excluded] = 100 * (1 - rest[-2] / rest[:FIELD].min())
        details[key] = dict(gain_pct_vs_disabled=gain, gain_pct_vs_best_after_omitting=omitted)
        print(key, details[key])
    write(out / 'ablation.json', dict(post_hoc=True, issued=ISSUED, **details))


if __name__ == '__main__':
    evaluate(Path(sys.argv[1]))
