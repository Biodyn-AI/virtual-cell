"""Freeze library-matched readout medians using receiving non-targeting controls only."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from competitive_crispri import dump, load
from competitive_median import file_hash
from competitive_turin import indices
from competitive_wtc_transfer30_sampling import METHODS, forecast_sizes


def pool(names, counts_by_suffix, values_by_suffix):
    template = next(iter(values_by_suffix.values()))
    sums = np.zeros_like(template, dtype=float)
    sizes = np.zeros(len(names), dtype=int)
    for suffix, counts in counts_by_suffix.items():
        weights = np.array(counts, dtype=int)
        weights[weights < 50] = 0
        sums += values_by_suffix[suffix] * weights[:, None]
        sizes += weights
    valid = sizes > 0
    return np.asarray(names)[valid].tolist(), sums[valid] / sizes[valid, None], sizes[valid]


def normalize_controls(cells, depths, normalizer):
    if not np.isfinite(normalizer) or normalizer <= 0:
        raise ValueError('Expected a finite positive normalization scale')
    normalized = cells.astype(float)
    normalized.data = np.log1p(
        normalized.data * normalizer / np.repeat(depths, np.diff(normalized.indptr))
    )
    return normalized


def read_controls(source, assignments, panel, normalizer=53912):
    import h5py

    with np.load(assignments) as idx:
        is_control = idx['targets'] == 'NT'
        nt = set(idx['barcodes'][is_control].tolist())
        counts = Counter(
            zip(idx['suffixes'][~is_control].tolist(), idx['targets'][~is_control].tolist())
        )
    with h5py.File(source, rdcc_nbytes=64 << 20) as handle:
        m = handle['matrix']
        axis = m['barcodes'].asstr()[:].tolist()
        needed = np.array([i for i, b in enumerate(axis) if b in nt], dtype=int)
        if len(needed) != len(nt):
            raise ValueError('Native RNA matrix does not contain every assigned control')
        native_genes = m['features/name'].asstr()[:]
        gex = m['features/feature_type'].asstr()[:] == 'Gene Expression'
        repeated = Counter(native_genes[gex].tolist())
        unique = {g: i for i, g in enumerate(native_genes) if gex[i] and repeated[g] == 1}
        genes = [g for g in panel if g in unique]
        selected_features = [unique[g] for g in genes]
        pointers = m['indptr'][:]  # Cell locations only. RNA values below are exclusively from NT cells.
        vals, cols = m['data'], m['indices']
        rows, features, control_indptr = [], [], [0]
        for i in needed:
            start, end = pointers[i : i + 2]
            rows.append(vals[start:end])
            features.append(cols[start:end])
            control_indptr.append(control_indptr[-1] + end - start)
        controls = sparse.csr_matrix(
            (np.concatenate(rows), np.concatenate(features), control_indptr),
            shape=(len(needed), len(native_genes)),
        )
        depths = np.asarray(controls[:, gex].sum(1)).ravel()
        positive = depths > 0
        cells = normalize_controls(
            controls[positive][:, selected_features], depths[positive], normalizer
        )
        suffixes = np.array([axis[i].rsplit('-', 1)[-1] for i in needed])[positive]
    return genes, cells, suffixes, counts


def freeze(source, assignments, frozen, spec, out, normalizer=53912):
    with np.load(frozen) as bank:
        panel = bank['genes'].tolist()
        names = bank['targets'].tolist()
    genes, cells, suffixes, counts = read_controls(source, assignments, panel, normalizer)
    suffix_counts, matrices, coverage = {}, {m: {} for m in METHODS}, {}
    for s, n_control in sorted(Counter(suffixes.tolist()).items()):
        ct = np.array([counts[s, name] for name in names])
        valid = ct >= 50
        coverage[s] = dict(positive_control_n=n_control, assigned_target_n=dict(zip(names, ct.tolist())))
        if n_control < 50 or not valid.any():
            continue
        suffix_counts[s] = ct
        bank, _ = forecast_sizes(cells[suffixes == s], [200, *ct[valid].tolist()], 77432 + int(s))
        for m in METHODS:
            x = np.zeros((len(names), len(genes)), dtype=np.float32)
            for i in np.flatnonzero(valid):
                x[i] = bank[200 if m.startswith('fixed_') else ct[i]][m.removeprefix('fixed_')]
            matrices[m][s] = x
        print(
            'Frozen control library', s, n_control, 'controls;', int(valid.sum()), 'targets', flush=True
        )
    pooled = {}
    for m in METHODS:
        targets, pred, n = pool(names, suffix_counts, matrices[m])
        pooled[m] = pred.astype(np.float32)
    np.savez_compressed(out, genes=genes, targets=targets, n=n, **pooled)
    seal = dict(
        sha256=file_hash(out),
        original_source_sha256=file_hash(source),
        registration_sha256=file_hash(spec),
        frozen_source_sha256=file_hash(frozen),
        assignments_sha256=file_hash(assignments),
        counts=coverage,
        normalizer=normalizer,
        genes=len(genes),
        targets=targets,
        draws=511,
    )
    dump(out.with_suffix('.json.gz'), seal)
    print(out, seal['sha256'], len(genes), len(targets), flush=True)


def aligned_errors(bank, observed, methods):
    target_ix = indices(observed['targets'].tolist(), bank['targets'].tolist())
    gene_ix = indices(observed['genes'].tolist(), bank['genes'].tolist())
    y = observed['h1_depth'][np.ix_(target_ix, gene_ix)]
    return {m: np.abs(y - bank[m]).mean(axis=1) for m in methods}


def score(bank, observed, observed_counts, out):
    receipt = load(bank.with_suffix('.json.gz'))
    actual = load(observed_counts)
    if file_hash(bank) != receipt['sha256'] or file_hash(observed) != actual['observed_sha256']:
        raise ValueError('Forecast or measurement differs from its receipt')
    with np.load(bank) as frozen, np.load(observed) as truth:
        targets = frozen['targets'].tolist()
        if set(targets) != set(truth['targets'].tolist()):
            raise ValueError('Different target populations in forecast and observed matrices')
        errors = aligned_errors(frozen, truth, METHODS)
    draws = np.random.default_rng(77432).integers(len(targets), size=(20000, len(targets)))
    comparisons = {}
    for m in METHODS:
        delta = errors['unchanged'] - errors[m]
        difference = errors[m] - errors['resampled']
        comparisons[m] = dict(
            mae=float(errors[m].mean()),
            gain_vs_unchanged=float(delta.mean()),
            ci95=np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(),
            wins=int((delta > 0).sum()),
            ties=int((delta == 0).sum()),
            gain_resampled_vs_method=float(difference.mean()),
            gain_resampled_vs_method_ci95=np.quantile(
                difference[draws].mean(1), [0.025, 0.975]
            ).tolist(),
            per_target_mae=dict(zip(targets, errors[m].tolist())),
        )
    differences = []
    for t in targets:
        for suffix, expected in receipt['counts'].items():
            estimate = expected['assigned_target_n'][t] if expected['positive_control_n'] >= 50 else 0
            estimate = estimate if estimate >= 50 else 0
            measured = actual['coverage'][t].get(suffix, 0)
            if estimate != measured:
                differences.append(
                    dict(target=t, suffix=suffix, assigned=estimate, positive_depth=measured)
                )
    dump(
        out,
        dict(
            forecast_sha256=receipt['sha256'],
            observed_sha256=actual['observed_sha256'],
            targets=targets,
            genes=receipt['genes'],
            counts_differences=differences,
            controls=actual['controls'],
            methods=comparisons,
        ),
    )
    print(
        {m: round(c['mae'], 8) for m, c in comparisons.items()},
        'target size discrepancies:',
        len(differences),
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    for command, names in [
        ('freeze', ('source', 'assignments', 'frozen', 'spec', 'out')),
        ('score', ('bank', 'observed', 'observed_counts', 'out')),
    ]:
        command_cli = sub.add_parser(command)
        for name in names:
            command_cli.add_argument(name, type=Path)
        if command == 'freeze':
            command_cli.add_argument('--normalizer', type=int, default=53912)
    args = vars(cli.parse_args())
    {'freeze': freeze, 'score': score}[args.pop('stage')](**args)
