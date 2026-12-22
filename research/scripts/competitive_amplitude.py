"""Choose H1 expression-error budgets on validation and score the frozen ranking trade-offs."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from competitive_arc_reference import read_splits
from competitive_arc_reference_kolf import add_donors, ranks
from competitive_arc_reference_predict import predict
from competitive_crispri import dump, load

GAINS = (0.0, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 0.25, 0.5, 0.75, 1.0)
BUDGETS = (1.0, 1.25, 2.0, 5.0)


def choose(ledger, baseline):
    eligible = {}
    for budget in BUDGETS:
        within = [k for k, v in ledger.items() if v['mae'] <= budget * baseline + 1e-12]
        eligible[str(budget)] = max(within, key=lambda k: (ledger[k]['pds'], -ledger[k]['mae']))
    eligible['lowest_error'] = min(ledger, key=lambda k: ledger[k]['mae'])
    eligible['highest_discrimination'] = max(ledger, key=lambda k: (ledger[k]['pds'], -ledger[k]['mae']))
    return eligible


def measured(path, targets, genes):
    with np.load(path) as original:
        group_index = {t: i for i, t in enumerate(original['groups'].tolist())}
        gene_index = {g: i for i, g in enumerate(original['genes'].tolist())}
        ix = [gene_index[g] for g in genes]
        y = original['mean'][[group_index[t] for t in targets]][:, ix]
        ntc = original['mean'][group_index['non-targeting'], ix]
    return y, y - ntc


def render(delta, center, control, gain, anchor):
    return np.maximum(0, control + anchor * center + gain * (delta - center)) - control


def score(delta, center, control, observed, truth, targets, genes, gain, anchor):
    prediction = render(delta, center, control, gain, anchor)
    own_ranks = ranks(truth, prediction, targets, genes)
    errors = np.mean(np.abs(control + prediction - observed), axis=1)
    return dict(
        pds=float(own_ranks.mean()),
        mae=float(errors.mean()),
        by_target_ranks=own_ranks.tolist(),
        by_target_error=errors.tolist(),
    )


def run(stage, raw, subsets, model_path, work, results):
    reg = load(raw / 'axis.json.gz')
    genes = reg['genes']
    splits = read_splits(raw)
    seal = results / 'competitive_amplitude_frozen.json.gz'
    with np.load(model_path) as model:
        center = model['center']
        control = model['control']
        if stage == 'freeze':
            val = sorted(splits['Validation'])
            ids = [reg['targets'].index(t) for t in val]
            effects = add_donors(raw, subsets, reg['targets'], genes)
            projected = predict(model, {k: x[ids] for k, x in effects.items()}, val)['delta']
            observed, truth = measured(work / 'official_validation_means.npz', val, genes)
            ledger = {}
            for anchor in (0, 1):
                for gain in GAINS:
                    key = f'anchor{anchor}_gain{gain:.8f}'
                    v = score(projected, center, control, observed, truth, val, genes, gain, anchor)
                    ledger[key] = dict(gain=gain, anchor=anchor, pds=v['pds'], mae=v['mae'])
            baseline = ledger['anchor0_gain0.00000000']['mae']
            selected = choose(ledger, baseline)
            dump(
                seal,
                dict(
                    choices=selected,
                    validation=ledger,
                    baseline=baseline,
                    model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                ),
            )
            print('frozen', selected, flush=True)
        else:
            saved = load(seal)
            if hashlib.sha256(model_path.read_bytes()).hexdigest() != saved['model_sha256']:
                raise ValueError('Base fit changed')
            with np.load(work / 'tail.npz') as bank:
                targets = bank['test_targets'].tolist()
                delta = bank['test']
                if bank['genes'].tolist() != genes:
                    raise ValueError('Gene axis differs')
            observed, truth = measured(work / 'official_test_means.npz', targets, genes)
            choices = dict(
                saved['choices'], unchanged='anchor0_gain0.00000000', registered_full='anchor1_gain1.00000000'
            )
            scores = {}
            for name, key in choices.items():
                rule = saved['validation'][key]
                scores[name] = score(
                    delta, center, control, observed, truth, targets, genes, rule['gain'], rule['anchor']
                )
            dump(
                results / 'competitive_amplitude_scores.json.gz',
                dict(
                    scores=scores,
                    targets=targets,
                    frozen_sha256=hashlib.sha256(seal.read_bytes()).hexdigest(),
                ),
            )
            print(
                [(name, round(row['pds'], 4), round(row['mae'], 5)) for name, row in scores.items()],
                flush=True,
            )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for key in ('raw', 'subsets', 'model', 'work', 'results'):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    run(a.stage, a.raw, a.subsets, a.model, a.work, a.results)
