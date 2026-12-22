"""Register an assay-matched held identity panel and bind all forecast inputs before outcome extraction."""

import argparse
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_median import file_hash


def reserve(catalogue, source_targets, previous_targets, genes):
    targets = set(catalogue) - {'NT'}
    forbidden = targets | set(source_targets) | set(previous_targets)
    return sorted(targets - set(source_targets) - set(previous_targets)), [
        g for g in genes if g not in forbidden
    ]


def panel(frozen, assignments, previous, output):
    with np.load(frozen) as src:
        original = src['targets'].tolist()
        genes = src['genes'].tolist()
    catalogues = []
    for path in assignments:
        with np.load(path) as a:
            catalogues.append(set(a['targets'].tolist()))
    if len(set(map(frozenset, catalogues))) != 1:
        raise ValueError('Guide target catalogues differ between the three source assays')
    assessed = set()
    for path in previous:
        with np.load(path) as o:
            assessed.update(o['targets'].tolist())  # Previous target NAMES only.
    reserved, genes = reserve(catalogues[0], original, assessed, genes)
    np.savez_compressed(output, targets=reserved, genes=genes)
    dump(
        output.with_suffix('.json.gz'),
        dict(
            original=original,
            previous_scored=sorted(assessed),
            reserved=reserved,
            genes=len(genes),
            catalogue=sorted(catalogues[0]),
            source=file_hash(frozen),
            previous_sha256=[file_hash(p) for p in previous],
            assignments_sha256=[file_hash(p) for p in assignments],
            sha256=file_hash(output),
        ),
    )


def manifest(directory, registration, code, output):
    required = ['panel.npz', 'panel.json.gz']
    for state in ('pilot', 'cm', 'npc'):
        required.extend(state + '/' + f for f in ('forecasts.npz', 'separate.npz', 'separate.json.gz'))
    hashes = {name: file_hash(directory / name) for name in required}
    sampled = {state: load(directory / state / 'separate.json.gz') for state in ('pilot', 'cm', 'npc')}
    dump(
        output,
        dict(
            files=hashes,
            registration=file_hash(registration),
            generating_code={p.name: file_hash(p) for p in code},
            assay_inputs={
                k: {s: rec[s] for s in ['original_source_sha256', 'assignments_sha256']}
                for k, rec in sampled.items()
            },
        ),
    )


def coverage_discrepancies(plan, actual, targets):
    mismatches = []
    for t in targets:
        for suffix, ref in sorted(plan.items()):
            n = ref['assigned_target_n'][t]
            expected = n if n >= 50 and ref['positive_control_n'] >= 50 else 0
            observed = actual.get(t, {}).get(suffix, 0)
            if expected != observed:
                mismatches.append((t, suffix, expected, observed))
    return mismatches


def audit(directory, verified, results, output):
    pre = load(verified)
    panels = {}
    for experiment in ('reserved', 'reserved-native'):
        d = directory / experiment
        receipt = load(d / 'pre-outcome.json.gz')
        if pre['seals'][experiment] != file_hash(d / 'pre-outcome.json.gz'):
            raise ValueError('Seal differs from the USB before-outcome verification')
        for name, digest in receipt['files'].items():
            if file_hash(d / name) != digest:
                raise ValueError('Frozen input changed: ' + name)
        states = {}
        for state in ('pilot', 'cm', 'npc'):
            b = d / state
            actual = load(b / 'observed.json.gz')
            settings = load(b / 'separate.json.gz')
            if actual['scales']['h1_depth'] != settings['normalizer']:
                raise ValueError('Forecast and readout use different normalization depths')
            metrics = load(results / f'competitive_wtc_transfer30_{experiment}_{state}_scores.json.gz')
            if metrics['forecast_sha256'] != receipt['files'][state + '/forecasts.npz'] or metrics[
                'observed_sha256'
            ] != file_hash(b / 'observed.npz'):
                raise ValueError('Readback forecast or observations differ for ' + state)
            with np.load(b / 'forecasts.npz') as forecast, np.load(b / 'observed.npz') as observed:
                targets = forecast['targets'].tolist()
                if set(targets) != set(observed['targets'].tolist()) or set(
                    forecast['genes'].tolist()
                ) != set(observed['genes'].tolist()):
                    raise ValueError('Population mismatch for ' + state)
            methods = metrics['methods']
            others = [m for m in methods if m != 'pooled_resampled']
            best = min(others, key=lambda m: methods[m]['mae'])
            states[state] = dict(
                targets=targets,
                genes=metrics['genes'],
                strongest=best,
                positive_lower_vs_all=all(methods[m]['ci95'][0] > 0 for m in others),
                positive_lower_vs_unchanged=methods['zero']['ci95'][0] > 0,
                estimates={
                    m: {k: v for k, v in methods[m].items() if k != 'per_target_mae'}
                    for m in ['pooled_resampled', 'zero', best]
                },
                controls=actual['controls'],
                scale=actual['scales']['h1_depth'],
                coverage_discrepancies=coverage_discrepancies(
                    settings['counts'], actual['coverage'], targets
                ),
            )
        panels[experiment] = dict(
            states=states,
            passed_unchanged=all(q['positive_lower_vs_unchanged'] for q in states.values()),
            passed_strongest=all(q['positive_lower_vs_all'] for q in states.values()),
        )
    dump(output, dict(panels=panels, preoutcome_sha256=file_hash(verified)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    ops = cli.add_subparsers(dest='stage', required=True)
    arm = ops.add_parser('panel')
    arm.add_argument('frozen', type=Path)
    arm.add_argument('output', type=Path)
    arm.add_argument('--assignments', required=True, nargs=3, type=Path)
    arm.add_argument('--previous', required=True, nargs='+', type=Path)
    lock = ops.add_parser('manifest')
    for n in ('directory', 'registration', 'output'):
        lock.add_argument(n, type=Path)
    lock.add_argument('--code', required=True, nargs='+', type=Path)
    checks = ops.add_parser('audit')
    for name in ('directory', 'verified', 'results', 'output'):
        checks.add_argument(name, type=Path)
    args = vars(cli.parse_args())
    {'panel': panel, 'manifest': manifest, 'audit': audit}[args.pop('stage')](**args)
