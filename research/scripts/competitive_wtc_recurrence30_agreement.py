"""Estimate the reliability of a pilot response from agreement between its two measured libraries."""

import argparse
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_median import file_hash
from competitive_wtc_recurrence30 import STATES, association, calibration, losses, splits


def reliability(first, second):
    """Under independent, zero-mean errors the cross-product estimates reproducible squared signal."""
    mean = (first + second) * 0.5
    total = np.sum(mean * mean, dtype=float)
    return float(np.clip(np.sum(first * second, dtype=float) / total, 0, 1)) if total > 0 else 0.0


def components(earlier):
    if len(earlier) != 2:
        raise ValueError("Two prior sequencing libraries are required")
    common = earlier.mean(axis=1, dtype=float)
    specific = earlier - common[:, None, :]
    a = reliability(*common)
    b = reliability(*specific)
    return a * common.mean(axis=0), b * specific.mean(axis=0), (a, b)


def freeze(work, plan):
    panel = load(work / 'panel.json.gz')
    if file_hash(work / 'panel.npz') != panel['sha256']:
        raise ValueError("Changed aligned source contrasts")
    with np.load(work / 'panel.npz') as bank:
        states = {k: bank[k] for k in STATES}
        errors = {k: losses(v, components) for k, v in states.items()}
        fitted = {s: calibration(states, s, errors) for s in STATES}
        values = {'genes': bank['genes'], 'targets': bank['targets']}
        weights = {}
        for name, libs in states.items():
            a, b = fitted[name]['mean_gain'], fitted[name]['specific_gain']
            seq = [components(libs[list(early)]) for early, _ in splits()]
            values[name] = np.stack([a * c + b * x for c, x, _ in seq])
            values[name + '_unit'] = np.stack([c + x for c, x, _ in seq])
            # Repeat the target-independent prediction at the scorer, keeping forecasts compact.
            values[name + '_common'] = np.stack(
                [fitted[name]['common_only_gain'] * c for c, _, _ in seq]
            )
            weights[name] = [w for _, _, w in seq]
        np.savez_compressed(work / 'agreement.npz', **values)
    dump(
        work / 'agreement.json.gz',
        dict(
            sha256=file_hash(work / 'agreement.npz'),
            panel_sha256=panel['sha256'],
            registration=file_hash(plan),
            trained=fitted,
            pilot_reliability=weights,
        ),
    )


def score(work, out):
    record = load(work / 'agreement.json.gz')
    base = load(work / 'scores.json.gz')
    if (
        file_hash(work / 'agreement.npz') != record['sha256']
        or base['panel'] != record['panel_sha256']
        or file_hash(work / 'panel.npz') != record['panel_sha256']
    ):
        raise ValueError("Source study or fitted adaptive model changed")
    with np.load(work / 'panel.npz') as observations, np.load(work / 'agreement.npz') as frozen:
        n = len(base['targets'])
        if base['targets'] != frozen['targets'].tolist() or not np.array_equal(
            frozen['genes'], observations['genes']
        ):
            raise ValueError("Adaptive and reference panels differ")
        draws = np.random.default_rng(301149).integers(n, size=(10000, n))
        results = {}
        for state in STATES:
            y = observations[state]
            fixed = {
                m: np.array(s['per_target_mae']) for m, s in base['reports'][state]['models'].items()
            }
            gains = {}
            errors = {}
            statistics = {}
            for name, suffix in [
                ('agreement', ''),
                ('agreement_unit', '_unit'),
                ('agreement_common', '_common'),
            ]:
                pred = frozen[state + suffix]
                local = []
                rho = []
                lo = []
                for i, (_, held) in enumerate(splits()):
                    truth = y[list(held)].mean(axis=0)
                    expected = np.broadcast_to(pred[i], truth.shape)
                    local.append(np.abs(truth - expected).mean(1))
                    _, _, match, jack = association(truth, expected)
                    rho.append(match)
                    lo.append(jack)
                errors[name] = np.mean(local, axis=0)
                estimate = float(np.mean(rho))
                leave = np.mean(lo, axis=0)
                err = np.sqrt((n - 1) / n * np.sum((leave - leave.mean()) ** 2))
                statistics[name] = dict(
                    mae=float(errors[name].mean()),
                    association=estimate,
                    association_interval=(
                        estimate + np.array([-1, 1]) * 1.959963984540054 * err
                    ).tolist(),
                    per_target_mae=errors[name].tolist(),
                )
            for name, vector in {**fixed, **errors}.items():
                benefit = vector - errors['agreement']
                gains[name] = dict(
                    mean=float(benefit.mean()),
                    wins=int((benefit > 0).sum()),
                    ties=int((benefit == 0).sum()),
                    interval=np.quantile(benefit[draws].mean(1), [0.025, 0.975]).tolist(),
                )
            best = min((k for k in gains if k != 'agreement'), key=lambda k: gains[k]['mean'])
            results[state] = dict(adaptations=statistics, gains=gains, best_alternative=best)
            print(
                state,
                'MAE',
                statistics['agreement']['mae'],
                'vs unchanged',
                gains['unchanged'],
                'vs original',
                gains['prior_calibrated'],
                'vs best',
                best,
                gains[best],
                flush=True,
            )
    dump(
        out,
        dict(
            results=results,
            trained=record['trained'],
            pilot_reliability=record['pilot_reliability'],
            forecasts=record['sha256'],
            original_report=file_hash(work / 'scores.json.gz'),
            registration=record['registration'],
            targets=base['targets'],
            genes=base['genes'],
        ),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='stage', required=True)
    for name, fields in [('freeze', ('work', 'plan')), ('score', ('work', 'out'))]:
        child = sub.add_parser(name)
        for field in fields:
            child.add_argument(field, type=Path)
    options = vars(p.parse_args())
    {'freeze': freeze, 'score': score}[options.pop('stage')](**options)
