"""Predict a finite-size RNA pseudobulk change from untreated cells alone."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import io, sparse, stats

from competitive_crispri import dump, load
from competitive_median import file_hash
from competitive_turin import TARGETS, indices

METHODS = (
    'unchanged',
    'cell_median',
    'zero_detection',
    'binomial',
    'resampled',
    'fixed_zero_detection',
    'fixed_binomial',
    'fixed_resampled',
)
STRATA = ('undetected', 'rare', 'intermediate', 'common')


def nonnegative_median(cells):
    """Exactly compute each median without materializing a dense cells-by-genes matrix."""
    columns = cells.tocsc()
    n, genes = columns.shape
    med = np.zeros(genes)
    lower, upper = (n - 1) // 2, n // 2
    for col in np.flatnonzero(np.diff(columns.indptr) > n - 1 - upper):
        start, end = columns.indptr[col : col + 2]
        zeros = n - (end - start)
        needed = [rank - zeros for rank in (lower, upper) if rank >= zeros]
        values = np.partition(columns.data[start:end], needed)
        med[col] = sum(values[k] for k in needed) / 2
    return med


def forecast_sizes(cells, sizes, seed, draws=511):
    cells = sparse.csr_matrix(cells, dtype=np.float64)
    cells.sum_duplicates()
    cells.eliminate_zeros()
    if len(sizes) == 0 or min(sizes) < 1 or cells.shape[0] < 1 or cells.data.min(initial=0) < 0:
        raise ValueError('Expected positive sample sizes and nonnegative control expression')
    mean = np.asarray(cells.mean(0)).ravel()
    frequency = cells.getnnz(axis=0) / cells.shape[0]
    positive = np.divide(mean, frequency, out=np.zeros_like(mean), where=frequency > 0)
    single = nonnegative_median(cells) - mean
    # Common prefixes give exact whole-cell bootstrap draws for every requested n.
    rng = np.random.default_rng(seed)
    sampled = rng.integers(cells.shape[0], size=(max(sizes), draws))
    totals = np.zeros((draws, cells.shape[1]), dtype=np.float64)
    last = 0
    estimates = {}
    for n in sorted(set(sizes)):
        block = sampled[last:n].T.reshape(-1)
        replicate = np.repeat(np.arange(draws), n - last)
        weights = sparse.coo_matrix(
            (np.ones(len(block)), (replicate, block)), shape=(draws, cells.shape[0])
        ).tocsr()
        totals += (weights @ cells).toarray()
        med = np.median(totals, axis=0) / n
        # A structurally constant feature has the same mean for every resample.
        med = np.where(np.abs(med - mean) < 1e-14, mean, med)
        estimates[n] = {
            'unchanged': np.zeros_like(mean),
            'cell_median': single,
            'zero_detection': np.where((1.0 - frequency) ** n >= 0.5, -mean, 0.0),
            'binomial': stats.binom.ppf(0.5, n, frequency) * positive / n - mean,
            'resampled': med - mean,
        }
        last = n
    return estimates, frequency


def wtc_controls(source, assignments, genes):
    import h5py

    with np.load(assignments) as selected:
        eligible = set(selected['barcodes'][selected['targets'] == 'NT'].tolist())
    with h5py.File(source) as handle:
        m = handle['matrix']
        barcodes = m['barcodes'].asstr()[:].tolist()
        features = m['features/name'].asstr()[:].tolist()
        types = m['features/feature_type'].asstr()[:]
        expression = np.flatnonzero(types == 'Gene Expression')
        native = [features[j] for j in expression]
        counts = Counter(native)
        positions = {g: i for i, g in enumerate(native) if counts[g] == 1}
        subset = [positions[g] for g in genes]
        sizes = m['shape'][:]
        pointers = m['indptr'][:]
        blocks = []
        ids = []
        for begin in range(0, len(barcodes), 2048):
            end = min(begin + 2048, len(barcodes))
            ix = [j for j, b in enumerate(barcodes[begin:end]) if b in eligible]
            if not ix:
                continue
            lo, hi = pointers[begin], pointers[end]
            chunk = sparse.csr_matrix(
                (m['data'][lo:hi], m['indices'][lo:hi], pointers[begin : end + 1] - lo),
                shape=(end - begin, sizes[0]),
            )[ix][:, expression]
            depths = np.asarray(chunk.sum(1)).ravel()
            if np.any(depths <= 0):
                raise ValueError('A released control has zero RNA library size')
            blocks.append((chunk[:, subset].astype(float), depths))
            ids.extend(barcodes[begin + j].rsplit('-', 1)[1] for j in ix)
    if len(ids) != len(eligible):
        raise ValueError('A filtered control was absent in the native matrix')
    return (
        sparse.vstack([b[0] for b in blocks]).tocsr(),
        np.concatenate([b[1] for b in blocks]),
        np.array(ids),
    )


def write_group(destination, cells, targets, genes, counts, seed, draws=511):
    sizes = [int(counts[t]) for t in targets]
    estimates, p = forecast_sizes(cells, [*sizes, 200], seed, draws)
    bank = {
        name: np.asarray(
            [
                estimates[200 if name.startswith('fixed_') else n][name.removeprefix('fixed_')]
                for n in sizes
            ],
            dtype=np.float32,
        )
        for name in METHODS
    }
    np.savez_compressed(
        destination,
        targets=np.array(targets),
        genes=np.array(genes),
        n=np.array(sizes),
        control_n=cells.shape[0],
        p=p,
        **bank,
    )


def freeze(source, assignments, coverage, bank, turin_counts, turin_controls, spec, out):
    out.mkdir(parents=True, exist_ok=True)
    meta = load(coverage)
    with np.load(bank) as project:
        targets = project['targets'].tolist()
        genes = project['genes'].tolist()
    original, depths, ids = wtc_controls(source, assignments, genes)
    packages = {}
    depths_by_name = {'h1_depth': 53912.0, 'wtc_depth': 1238.0}
    for depth, normalizer in depths_by_name.items():
        normalized = original.copy()
        normalized.data = np.log1p(
            normalized.data * normalizer / np.repeat(depths, np.diff(normalized.indptr))
        )
        for batch in ('1', '2', '3', '4'):
            dest = out / (depth + '_' + batch + '.npz')
            counts = {t: meta['coverage'][t][batch] for t in targets}
            write_group(dest, normalized[ids == batch], targets, genes, counts, 77432 + int(batch))
            packages[dest.name] = file_hash(dest)
    for state in ('turin', 'turin_primed'):
        import csv

        labels = (turin_controls / (state + '-genes.txt')).read_text().splitlines()
        cells = io.mmread(turin_controls / (state + '.mtx.gz')).tocsr()[:, indices(labels, genes)]
        with (turin_counts / (state + '_coverage.tsv')).open() as f:
            rows = [r for r in csv.DictReader(f, delimiter='\t') if r['eligible'] == 'TRUE']
        counts = {r['target']: int(r['target_cells']) for r in rows}
        if {int(r['control_cells']) for r in rows} != {cells.shape[0]}:
            raise ValueError('Different Turin control cohort')
        dest = out / (state + '.npz')
        write_group(dest, cells, list(TARGETS), genes, counts, 77437 + (state == 'turin_primed'))
        packages[dest.name] = file_hash(dest)
    dump(
        out / 'sampling_seal.json.gz',
        dict(
            draws=511,
            matched=packages,
            plan_sha256=file_hash(spec),
            coverage_sha256=file_hash(coverage),
            assay_sha256=file_hash(source),
            assignment_sha256=file_hash(assignments),
            prior_bank=file_hash(bank),
            turin_controls_sha256={
                f.name: file_hash(f) for f in sorted(turin_controls.glob('*.mtx.gz'))
            },
        ),
    )
    print('Sampling seal', file_hash(out / 'sampling_seal.json.gz'), flush=True)


def score(forecasts, pilot, turin, out):
    seal = load(forecasts / 'sampling_seal.json.gz')
    for name, digest in seal['matched'].items():
        if file_hash(forecasts / name) != digest:
            raise ValueError('Changed forecast ' + name)
    report = {}
    rng = np.random.default_rng(77432)
    for state in ('h1_depth', 'wtc_depth', 'turin', 'turin_primed'):
        is_pilot = state.endswith('depth')
        batch_names = ['1', '2', '3', '4'] if is_pilot else [None]
        all_errors = []
        all_strata = []
        condition = {}
        with np.load(pilot if is_pilot else turin / (state + '.npz')) as obs:
            for batch in batch_names:
                which = (state + '_' + batch) if is_pilot else state
                with np.load(forecasts / (which + '.npz')) as bank:
                    names = bank['targets'].tolist()
                    genes = bank['genes'].tolist()
                    freq = bank['p']
                    truth = obs[which if is_pilot else 'effect'][
                        np.ix_(
                            indices(obs['targets_' + batch if is_pilot else 'targets'].tolist(), names),
                            indices(obs['genes'].tolist(), genes),
                        )
                    ]
                    err = []
                    stratum = []
                    masks = [
                        freq == 0,
                        (freq > 0) & (freq <= 0.005),
                        (freq > 0.005) & (freq <= 0.05),
                        freq > 0.05,
                    ]
                    for method in METHODS:
                        error = np.abs(truth - bank[method])
                        err.append(error.mean(1))
                        stratum.append(
                            [
                                error[:, mask].mean(1) if mask.any() else np.full(len(names), np.nan)
                                for mask in masks
                            ]
                        )
                    condition[str(batch)] = dict(
                        control_n=int(bank['control_n']),
                        min_treated=int(bank['n'].min()),
                        max_treated=int(bank['n'].max()),
                        mae=dict(zip(METHODS, np.array(err).mean(1).tolist())),
                        stratum_genes=dict(zip(STRATA, [int(mask.sum()) for mask in masks])),
                    )
                    all_errors.append(err)
                    all_strata.append(stratum)
        avg = np.mean(all_errors, axis=0)
        draws = rng.integers(0, len(names), (20000, len(names)))
        counts = np.isfinite(all_strata).sum(axis=0)
        total = np.nansum(all_strata, axis=0)
        strata = np.divide(total, counts, out=np.full_like(total, np.nan), where=counts != 0)
        scores = {}
        for i, method in enumerate(METHODS):
            gain = avg[0] - avg[i]
            difference = avg[i] - avg[METHODS.index('resampled')]
            by_stratum = {s: float(v) for s, v in zip(STRATA, strata[i].mean(1)) if np.isfinite(v)}
            scores[method] = dict(
                mae=float(avg[i].mean()),
                gain_vs_zero=float(gain.mean()),
                gain95=np.quantile(gain[draws].mean(1), [0.025, 0.975]).tolist(),
                wins=int((gain > 0).sum()),
                empirical_reduction=float(difference.mean()),
                empirical_reduction95=np.quantile(difference[draws].mean(1), [0.025, 0.975]).tolist(),
                per_target_mae=dict(zip(names, avg[i].tolist())),
                stratum_mae=by_stratum,
            )
        report[state] = dict(targets=names, genes=len(genes), conditions=condition, methods=scores)
    gate = (
        report['h1_depth']['methods']['resampled']['gain95'][0] > 0
        and report['turin']['methods']['resampled']['wins'] >= 4
        and report['turin']['methods']['resampled']['gain_vs_zero'] > 0
    )
    dump(
        out,
        dict(
            scores=report, passed=bool(gate), seal_sha256=file_hash(forecasts / 'sampling_seal.json.gz')
        ),
    )
    for state, s in report.items():
        print(state, {k: round(v['mae'], 8) for k, v in s['methods'].items()}, flush=True)


def predict(controls, genes, n, seed, out):
    """Export measurement-level contrasts for a planned group of n cells on the supplied axis."""
    cells = sparse.load_npz(controls).tocsr()
    symbols = genes.read_text().splitlines()
    if cells.shape[1] != len(symbols) or len(set(symbols)) != len(symbols):
        raise ValueError('Expected one unique symbol per normalized control matrix column')
    if not np.all(np.isfinite(cells.data)):
        raise ValueError('Control measurements must be finite')
    forecasts, p = forecast_sizes(cells, [n], seed)
    np.savez_compressed(out, genes=symbols, n=n, control_n=cells.shape[0], detection=p, **forecasts[n])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    for op, fields in [
        (
            'freeze',
            (
                'source',
                'assignments',
                'coverage',
                'bank',
                'turin_counts',
                'turin_controls',
                'spec',
                'out',
            ),
        ),
        ('score', ('forecasts', 'pilot', 'turin', 'out')),
    ]:
        p = sub.add_parser(op)
        for field in fields:
            p.add_argument(field, type=Path)
    predict_cli = sub.add_parser('predict', description=predict.__doc__)
    predict_cli.add_argument(
        'controls', type=Path, help='SciPy CSR NPZ of normalized log1p control cells × genes'
    )
    predict_cli.add_argument(
        'genes', type=Path, help='One unique gene symbol per matrix column on separate lines'
    )
    predict_cli.add_argument('n', type=int, help='Planned number of cells pooled in the treatment')
    predict_cli.add_argument('out', type=Path)
    predict_cli.add_argument('--seed', type=int, default=77433)
    args = vars(cli.parse_args())
    {'freeze': freeze, 'score': score, 'predict': predict}[args.pop('stage')](**args)
