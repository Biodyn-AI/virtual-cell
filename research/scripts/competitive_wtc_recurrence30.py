"""Forecast matched WTC11 downstream transcription in two disjoint sequencing libraries."""

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_median import file_hash

STATES = ("stem", "cm", "npc")
GAINS = (0.0, 1 / 16, 0.25, 0.5, 0.75, 1.0)
METHODS = ("joint", "liu", "conditional", "reliability")


def splits():
    return [(pair, tuple(i for i in range(4) if i not in pair)) for pair in combinations(range(4), 2)]


def predict(earlier, mean_gain, specific_gain):
    """Apply fixed gains to the common and intervention-specific response in the two prior libraries."""
    earlier = np.asarray(earlier)
    if earlier.ndim != 3 or earlier.shape[0] != 2 or not earlier.shape[1] or not earlier.shape[2]:
        raise ValueError("Two aligned prior libraries with target and gene axes are required")
    prior = earlier.mean(0, dtype=np.float64)
    common = prior.mean(0)
    return mean_gain * common + specific_gain * (prior - common)


def losses(libraries, agreement_components=None):
    candidates = list(product(GAINS, repeat=2))
    errors = np.zeros(len(candidates))
    for early, late in splits():
        if agreement_components is None:
            preceding = libraries[list(early)].mean(0, dtype=np.float64)
            common = preceding.mean(0)
            difference = preceding - common
        else:
            common, difference, _ = agreement_components(libraries[list(early)])
        truth = libraries[list(late)].mean(0, dtype=np.float64)
        for i, (a, b) in enumerate(candidates):
            errors[i] += np.abs(truth - a * common - b * difference).mean() / 6
    return errors


def calibration(panel, held, saved_losses=None):
    """Only the other cell states supply outcomes for selecting a pilot-to-confirmation coefficient."""
    source_names = sorted(k for k in panel if k != held)
    if len(source_names) != 2:
        raise ValueError("Two external calibration states are required")
    errors = np.mean(
        [losses(panel[k]) if saved_losses is None else saved_losses[k] for k in source_names], 0
    )
    grid = list(product(GAINS, repeat=2))
    a, b = grid[int(np.argmin(errors))]
    common_only = min((i for i, pair in enumerate(grid) if pair[1] == 0), key=lambda i: errors[i])
    return dict(
        trained_states=source_names,
        mean_gain=a,
        specific_gain=b,
        common_only_gain=grid[common_only][0],
        source_mae=errors.min(),
        grid_losses=errors.tolist(),
    )


def association(truth, forecast):
    from competitive_feng_blend import identity_statistic

    advantage, leave = identity_statistic(truth, forecast)
    centered_y = truth - truth.mean(1, keepdims=True)
    centered_x = forecast - forecast.mean(1, keepdims=True)
    denominator = np.linalg.norm(centered_y, axis=1) * np.linalg.norm(centered_x, axis=1)
    aligned = np.divide(
        np.sum(centered_y * centered_x, axis=1),
        denominator,
        out=np.zeros(len(truth)),
        where=denominator > 1e-12,
    )
    matched = float(aligned.mean())
    return matched, matched - advantage, advantage, leave


def mismatch_error(truth, forecast):
    """Average over every wrong source intervention for each observed intervention."""
    return np.array(
        [np.abs(forecast[np.arange(len(truth)) != i] - y).mean() for i, y in enumerate(truth)]
    )


def prepare(states, frozen, plan, out):
    from competitive_wtc_states30 import index

    out.mkdir(parents=True, exist_ok=True)
    source_hash = file_hash(frozen / 'frozen.npz')
    if source_hash != load(frozen / 'seal.json.gz')['sha256']:
        raise ValueError("Changed original source forecasts")
    receipts = {k: load(path / 'observed.json.gz') for k, path in states.items()}
    common = None
    provenance = {}
    with np.load(frozen / 'frozen.npz') as source:
        genes = source['genes'].tolist()
        roster = source['targets'].tolist()
        if len(set(genes)) != 18014 or set(genes).intersection(roster):
            raise ValueError("Unexpected downstream WTC11 RNA panel")
        for k, path in states.items():
            fingerprint = file_hash(path / 'observed.npz')
            info = receipts[k]
            if fingerprint != info['observed_sha256'] or info['scales']['h1_depth'] != 53912.0:
                raise ValueError("Wrong observed file or normalization")
            complete = {
                t
                for t in roster
                if all(
                    info['controls'].get(str(i), 0) >= 50
                    and info['coverage'].get(t, {}).get(str(i), 0) >= 50
                    for i in range(1, 5)
                )
            }
            common = complete if common is None else common & complete
            provenance[k] = dict(
                outcomes=fingerprint,
                receipt=file_hash(path / 'observed.json.gz'),
                complete_targets=sorted(complete),
                controls=info['controls'],
            )
        targets = [t for t in roster if t in common]
        if len(targets) < 3:
            raise ValueError(
                "Fewer than three interventions have complete independent library measurements"
            )
        row_ix = index(roster, targets)
        arrays = {m: source[m][row_ix] for m in METHODS}
    for k, path in states.items():
        with np.load(path / 'observed.npz') as observed:
            cols = index(observed['genes'].tolist(), genes)
            arrays[k] = np.stack(
                [
                    observed[f'h1_depth_{i}'][
                        np.ix_(index(observed[f'targets_{i}'].tolist(), targets), cols)
                    ]
                    for i in range(1, 5)
                ]
            )
            if not np.isfinite(arrays[k]).all():
                raise ValueError("Missing per-library response")
    np.savez_compressed(out / 'panel.npz', genes=genes, targets=targets, **arrays)
    dump(
        out / 'panel.json.gz',
        dict(
            sha256=file_hash(out / 'panel.npz'),
            source_forecast=source_hash,
            source_files=provenance,
            registration=file_hash(plan),
            genes=len(genes),
            targets=targets,
            omitted=[t for t in roster if t not in common],
        ),
    )


def freeze(work):
    record = load(work / 'panel.json.gz')
    if file_hash(work / 'panel.npz') != record['sha256']:
        raise ValueError("Changed registered extraction")
    with np.load(work / 'panel.npz') as panel:
        arrays = {s: panel[s] for s in STATES}
        errors = {s: losses(y) for s, y in arrays.items()}
        settings = {s: calibration(arrays, s, errors) for s in STATES}
        forecasts = {
            s: np.stack(
                [
                    predict(
                        arrays[s][list(pair)], settings[s]['mean_gain'], settings[s]['specific_gain']
                    )
                    for pair, _ in splits()
                ]
            )
            for s in STATES
        }
        np.savez_compressed(
            work / 'forecasts.npz', targets=panel['targets'], genes=panel['genes'], **forecasts
        )
    dump(
        work / 'forecasts.json.gz',
        dict(
            sha256=file_hash(work / 'forecasts.npz'),
            panel_sha256=record['sha256'],
            trained=settings,
            gains=GAINS,
            splits=[[[j + 1 for j in indices] for indices in pair] for pair in splits()],
        ),
    )


def score(work, out):
    record = load(work / 'forecasts.json.gz')
    panel = load(work / 'panel.json.gz')
    if (
        file_hash(work / 'forecasts.npz') != record['sha256']
        or file_hash(work / 'panel.npz') != record['panel_sha256']
    ):
        raise ValueError("Changed forecast or evaluation panel")
    with np.load(work / 'panel.npz') as f, np.load(work / 'forecasts.npz') as frozen:
        targets = f['targets'].tolist()
        if frozen['targets'].tolist() != targets or not np.array_equal(frozen['genes'], f['genes']):
            raise ValueError("Forecast and observation axes differ")
        states = {k: f[k] for k in STATES}
        donors = {k: f[k].astype(float) for k in METHODS}
        n = len(targets)
        rng = np.random.default_rng(301149).integers(n, size=(10000, n))
        rows = {}
        for state, libs in states.items():
            n_splits = len(splits())
            by_method = {}
            raw_mismatch = []
            source = {k: y.mean(0, dtype=float) for k, y in states.items() if k != state}
            external = {'cross_' + k: v for k, v in source.items()}
            external['cross_mean'] = np.mean(list(source.values()), axis=0)
            external.update({k: v for k, v in donors.items() if k != 'reliability' or state != 'stem'})
            locked = frozen[state]
            for i, (early, late) in enumerate(splits()):
                x = libs[list(early)].mean(0, dtype=float)
                y = libs[list(late)].mean(0, dtype=float)
                common = np.broadcast_to(x.mean(0), x.shape)
                forecasts = {
                    **external,
                    'unchanged': np.zeros_like(x),
                    'prior_raw': x,
                    'prior_common': common,
                    'prior_common_calibrated': common * record['trained'][state]['common_only_gain'],
                    'prior_calibrated': locked[i],
                }
                raw_mismatch.append(mismatch_error(y, x))
                for method, values in forecasts.items():
                    store = by_method.setdefault(method, dict(errors=[], correlations=[], jackknife=[]))
                    diagonal, off, gap, leave = association(y, values)
                    store['errors'].append(np.abs(values - y).mean(1))
                    store['correlations'].append((diagonal, off, gap))
                    store['jackknife'].append(leave)
            estimates = {k: np.mean(e['errors'], axis=0) for k, e in by_method.items()}
            correlation = {k: np.mean(e['correlations'], axis=0) for k, e in by_method.items()}
            leave = {k: np.mean(e['jackknife'], axis=0) for k, e in by_method.items()}

            def delta_mae(first, second):
                d = first - second
                return dict(
                    mean=float(d.mean()),
                    interval=np.quantile(d[rng].mean(1), [0.025, 0.975]).tolist(),
                    wins=int((d > 0).sum()),
                    ties=int((d == 0).sum()),
                )

            def correlation_difference(first, second):
                d = correlation[first][2] - correlation[second][2]
                partial = leave[first] - leave[second]
                se = np.sqrt((n - 1) / n * np.sum((partial - partial.mean()) ** 2))
                return dict(
                    mean=float(d), interval=(d + np.array([-1, 1]) * 1.959963984540054 * se).tolist()
                )

            report = {}
            for name, errors in estimates.items():
                diagonal, off, gap = correlation[name]
                report[name] = dict(
                    mae=float(errors.mean()),
                    matched=float(diagonal),
                    mismatched=float(off),
                    advantage=float(gap),
                    advantage_vs_zero=correlation_difference(name, 'unchanged'),
                    advantage_vs_raw=correlation_difference(name, 'prior_raw'),
                    mae_gain_vs_unchanged=delta_mae(estimates['unchanged'], errors),
                    gain_of_calibrated_over_method=delta_mae(errors, estimates['prior_calibrated']),
                    per_target_mae=errors.tolist(),
                )
            mismatch = np.mean(raw_mismatch, axis=0)
            best = min(
                (k for k in estimates if k != 'prior_calibrated'), key=lambda k: estimates[k].mean()
            )
            rows[state] = dict(
                models=report,
                best_other_mae=best,
                raw_mismatched_mae=float(mismatch.mean()),
                raw_matching_mae_gain=delta_mae(mismatch, estimates['prior_raw']),
                splits=n_splits,
            )
            print(
                state,
                'other-state gains',
                record['trained'][state]['mean_gain'],
                record['trained'][state]['specific_gain'],
                'MAE',
                {k: round(v['mae'], 7) for k, v in report.items()},
                'raw association',
                report['prior_raw']['advantage'],
                flush=True,
            )
    dump(
        out,
        dict(
            study='within-experiment disjoint sequencing libraries',
            targets=targets,
            genes=panel['genes'],
            panel=panel['sha256'],
            forecasts=record['sha256'],
            settings=record['trained'],
            reports=rows,
            target_bootstrap_draws=10000,
            associations='paired leave-one-intervention-out jackknife',
        ),
    )


def export(work, out):
    """Package the two sets of coefficients and measured axes without any treated outcomes."""
    outputs = {}
    for label, report, bank in [
        ('constant', 'forecasts', 'forecasts'),
        ('agreement', 'agreement', 'agreement'),
    ]:
        receipt = load(work / (report + '.json.gz'))
        if file_hash(work / (bank + '.npz')) != receipt['sha256']:
            raise ValueError("Changed registered model")
        outputs[label + '_gains'] = np.array(
            [[receipt['trained'][s][k] for k in ('mean_gain', 'specific_gain')] for s in STATES]
        )
    with np.load(work / 'panel.npz') as axes:
        np.savez_compressed(
            out, genes=axes['genes'], targets=axes['targets'], states=np.array(STATES), **outputs
        )


def forecast(model, state, early, out, law='constant'):
    from competitive_wtc_states30 import index

    if law not in ('constant', 'agreement'):
        raise ValueError("Unknown prior-library observation rule")
    # Deployment opens a coefficient-only package and two prior libraries. No later expression is supplied.
    with np.load(model) as fitted, np.load(early) as supplied:
        genes = fitted['genes'].tolist()
        targets = fitted['targets'].tolist()
        ids = supplied['library_ids'].tolist()
        if len(ids) != 2 or len(set(ids)) != 2:
            raise ValueError("Two distinct earlier libraries are required")
        if set(targets) != set(supplied['targets'].tolist()) or set(genes) != set(
            supplied['genes'].tolist()
        ):
            raise ValueError("Expected the fitted intervention and downstream gene panel")
        rr = index(supplied['targets'].tolist(), targets)
        cc = index(supplied['genes'].tolist(), genes)
        supplied_values = supplied['libraries']
        if (
            supplied_values.shape != (2, len(targets), len(genes))
            or not np.isfinite(supplied_values).all()
        ):
            raise ValueError("Earlier expression is incomplete")
        libraries = supplied_values[np.ix_([0, 1], rr, cc)]
        a, b = fitted[law + '_gains'][fitted['states'].tolist().index(state)]
        if law == 'constant':
            prediction = predict(libraries, a, b)
        else:
            from competitive_wtc_recurrence30_agreement import components

            common, residual, _ = components(libraries)
            prediction = a * common + b * residual
        np.savez_compressed(
            out,
            targets=targets,
            genes=genes,
            prediction=prediction,
            state=state,
            library_ids=ids,
            law=law,
        )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='stage', required=True)
    for name, fields in [
        ('prepare', (*STATES, 'frozen', 'plan', 'out')),
        ('freeze', ('work',)),
        ('score', ('work', 'out')),
        ('export', ('work', 'out')),
        ('predict', ('model', 'state', 'early', 'out')),
    ]:
        stage = sub.add_parser(name)
        for key in fields:
            stage.add_argument(key, type=str if key == 'state' else Path)
        if name == 'predict':
            stage.add_argument('--law', choices=('constant', 'agreement'), default='constant')
    opts = vars(p.parse_args())
    stage = opts.pop('stage')
    if stage == 'prepare':
        opts['states'] = {s: opts.pop(s) for s in STATES}
    {'prepare': prepare, 'freeze': freeze, 'score': score, 'predict': forecast, 'export': export}[stage](
        **opts
    )
