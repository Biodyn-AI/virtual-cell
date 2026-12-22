"""Forecast the directly repressed transcript with an explicitly calibrated retention."""
import argparse
import hashlib
from pathlib import Path
import warnings

import numpy as np

from competitive_crispri import DEV, dump, load
from competitive_crispri_conditioned import read_split
from competitive_crispri_genome import archived_screen, extract


def retained(control, effect):
    start = np.expm1(control)
    end = np.maximum(0., np.expm1(control + effect))
    return np.clip((end + .01) / (start + .01), .01, 1.)


def own(path, stocks, origin, splits, library, save, operation, archived=None):
    targets, genes = origin['targets'], origin['genes']
    position = {g: i for i, g in enumerate(genes)}
    donors = []
    for s in DEV:
        with np.load(stocks / (s + '.npz')) as src:
            base, effect = src['control'], src['effect']
        donors.append([retained(base[position[t]], effect[i, position[t]]) if t in position else np.nan for i, t in enumerate(targets)])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'All-NaN slice')
        source = np.nanmedian(donors, axis=0)
    def read(screen, names, labels):
        if archived is not None:
            return archived_screen(archived, screen, targets, names, labels)
        return extract(library, screen, genes, names, labels)

    def build(screen, names):
        rec = read(screen, names, True)
        x = np.array([rec['control'][position[t]] if t in position else np.nan for t in names])
        raw = np.array([rec['effect'][j, position[t]] if t in position else np.nan for j, t in enumerate(names)])
        valid = np.isfinite(x + raw) & (x > 0)
        return x, raw, valid
    seal = save / 'competitive_crispri_own_frozen.json.gz'
    if operation == 'freeze':
        train, val, test = [[targets[i] for i in splits[k]] for k in ('Training', 'Validation', 'Test')]
        x, y, ok = build('H1_2025', train)
        fitted = retained(x[ok], y[ok])
        prior = float(np.median(fitted))
        source = np.where(np.isfinite(source), source, prior)
        def features(names, baseline):
            return np.stack([np.log(source[[targets.index(t) for t in names]]), baseline], axis=1)
        signals = features(train, x)[ok]
        center = signals.mean(axis=0)
        sd = np.maximum(signals.std(axis=0), 1e-6)
        z = (signals - center) / sd
        avg = np.log(fitted).mean()
        slopes = np.linalg.solve(z.T @ z + np.eye(2) * 5, z.T @ (np.log(fitted) - avg))
        def predict(names, control):
            estimated = np.clip(np.exp(avg + (features(names, control) - center) / sd @ slopes), .01, 1.)
            rules = dict(fixed_80_percent=np.full(len(names), .2), H1_median=np.full(len(names), prior),
                         donor_retention=source[[targets.index(t) for t in names]], H1_regression=estimated,
                         zero=np.ones(len(names)))
            return {k: np.log1p(np.expm1(control) * r) - control for k, r in rules.items()}
        vc, vy, ok = build('H1_2025', val)
        val_errors = {k: float(np.abs(v[ok] - vy[ok]).mean()) for k, v in predict(val, vc).items()}
        choice = min(val_errors, key=val_errors.get)
        cases = {}
        for screen, names in [('H1_2025', test), ('GWCD4i', targets)]:
            cc = read(screen, names, False)['control']
            controls = np.array([cc[position[t]] if t in position else np.nan for t in names])
            pred = predict(names, controls)
            cases[screen] = {t: {k: float(v[i]) for k, v in pred.items()} for i, t in enumerate(names) if np.isfinite(controls[i])}
        dump(seal, dict(choice=choice, validation_mae=val_errors, cases=cases, prior=prior))
        print('Frozen', choice, hashlib.sha256(seal.read_bytes()).hexdigest(), flush=True)
    else:
        frozen = load(seal)
        scores = {}
        for screen, pj in frozen['cases'].items():
            names = list(pj)
            controls, observed, valid = build(screen, names)
            names = [t for t, k in zip(names, valid) if k]
            values = observed[valid]
            rows = {k: np.array([pj[t][k] for t in names]) for k in next(iter(pj.values()))}
            if screen == 'H1_2025':
                info = load(save / 'competitive_crispri_conditioned_frozen.json.gz')
                with np.load(path) as bank:
                    profiles = bank['selected_scaled']
                rows['old_kernel'] = np.array([profiles[info['test_order'].index(t), position[t]] for t in names])
            scores[screen] = {k: float(np.mean(np.abs(v - values))) for k, v in rows.items()}
            selected_error = np.abs(rows[frozen['choice']] - values)
            comparator = np.abs(rows['old_kernel' if screen == 'H1_2025' else 'zero'] - values)
            rng = np.random.default_rng(3233)
            interval = np.quantile(rng.choice(selected_error - comparator, (5000, len(values))).mean(axis=1), [.025, .975])
            print(screen, len(names), scores[screen], flush=True)
            scores[screen].update(n=len(names), paired_interval=interval.tolist(), targets=names)
        dump(save / 'competitive_crispri_own_scores.json.gz', dict(scores=scores, frozen_sha256=hashlib.sha256(seal.read_bytes()).hexdigest()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for k in ('scratch', 'splits', 'library', 'results'):
        cli.add_argument(k, type=Path)
    cli.add_argument('--archived-screens', type=Path, help='Read the original archived aligned screen arrays')
    args = cli.parse_args()
    origin = load(args.results / 'competitive_crispri_genome_frozen.json.gz')
    own(args.scratch / 'conditioned_bank.npz', args.scratch / 'genome', origin, read_split(args.splits, origin['targets']),
        args.library, args.results, args.stage, args.archived_screens)
