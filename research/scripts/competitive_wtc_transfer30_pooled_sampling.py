"""Forecast a library-weighted RNA measurement by pooling simulated draws before the median."""

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse

from competitive_crispri import dump, load
from competitive_median import file_hash
from competitive_turin import indices
from competitive_wtc_transfer30_states_sampling import aligned_errors, read_controls

METHODS = ('resampled', 'fixed_resampled', 'zero_detection', 'fixed_zero_detection')


def pooled_forecasts(controls, counts_by_suffix, draws=511, block=384):
    samples = {s: np.array(n, dtype=int) for s, n in counts_by_suffix.items()}
    total = np.sum(list(samples.values()), axis=0)
    if np.any(total < 1):
        raise ValueError('A planned target lacks a covered library')
    ngenes = next(iter(controls.values())).shape[1]
    # Different libraries have independent seeded draws. Within each library
    # shared prefixes use precisely the matched-size samples from the original test.
    increments = {}
    for s, cells in controls.items():
        counts = samples[s]
        needed = sorted({200, *counts[counts > 0].tolist()})
        selected = np.random.default_rng(77432 + int(s)).integers(
            cells.shape[0], size=(max(needed), draws)
        )
        last = 0
        increments[s] = {}
        for n in needed:
            columns = selected[last:n].T.reshape(-1)
            rows = np.repeat(np.arange(draws), n - last)
            increments[s][n] = sparse.coo_matrix(
                (np.ones(len(columns)), (rows, columns)), shape=(draws, cells.shape[0])
            ).tocsr()
            last = n

    outputs = {m: np.zeros((len(total), ngenes), dtype=np.float32) for m in METHODS}
    for lo in range(0, ngenes, block):
        hi = min(ngenes, lo + block)
        shape = len(total), draws, hi - lo
        simulated, fixed = np.zeros(shape), np.zeros(shape)
        origin = np.zeros((len(total), hi - lo))
        prob_zero, fixed_prob_zero = np.ones_like(origin), np.ones_like(origin)
        for s, cells in controls.items():
            subset = cells[:, lo:hi].tocsr()
            factor = samples[s] / total
            origin += factor[:, None] * np.asarray(subset.mean(0)).ravel()
            absence = 1 - subset.getnnz(0) / subset.shape[0]
            prob_zero *= absence[None, :] ** samples[s][:, None]
            fixed_prob_zero *= absence[None, :] ** np.where(samples[s] > 0, 200, 0)[:, None]
            cumulative = np.zeros((draws, hi - lo))
            for n, increment in increments[s].items():
                cumulative += (increment @ subset).toarray()
                # Sum contributions before taking the marginal median of the combined group.
                ix = np.flatnonzero(samples[s] == n)
                for i in ix:
                    simulated[i] += cumulative / total[i]
                if n == 200:
                    fixed += cumulative[None, :, :] * (factor / 200.0)[:, None, None]
        for name, replicates in [('resampled', simulated), ('fixed_resampled', fixed)]:
            outputs[name][:, lo:hi] = np.median(replicates, axis=1) - origin
        for name, prob in [('zero_detection', prob_zero), ('fixed_zero_detection', fixed_prob_zero)]:
            outputs[name][:, lo:hi] = np.where(prob >= 0.5, -origin, 0.0)
    return outputs


def freeze(source, assignments, panel, out, normalizer=53912):
    with np.load(panel) as original:
        targets = original['targets'].tolist()
        genes, cells, suffixes, counts = read_controls(
            source, assignments, original['genes'].tolist(), normalizer
        )
    available = {s: cells[suffixes == s] for s in sorted(set(suffixes)) if (suffixes == s).sum() >= 50}
    by_suffix = {s: [counts[s, t] if counts[s, t] >= 50 else 0 for t in targets] for s in available}
    supported = np.sum(list(by_suffix.values()), axis=0) > 0
    names = np.array(targets)[supported]
    used = {s: np.asarray(v)[supported] for s, v in by_suffix.items()}
    preds = pooled_forecasts(available, used)
    np.savez_compressed(out, targets=names, genes=genes, **preds)
    print(file_hash(out), len(names), len(genes), flush=True)


def score(forecasts, observed, old, observed_counts, spec, out):
    # Old is either the original per-library pilot banks directory, or the pooled CM/NPC bank.
    receipt = load(observed_counts)
    if file_hash(observed) != receipt['observed_sha256']:
        raise ValueError('Observed matrix differs from its receipt')
    with np.load(forecasts) as bank, np.load(observed) as measured:
        targets = bank['targets'].tolist()
        genes = bank['genes'].tolist()
        errors = {'pooled_' + m: e for m, e in aligned_errors(bank, measured, METHODS).items()}
        zero = {
            'targets': bank['targets'],
            'genes': bank['genes'],
            'zero': np.zeros((len(targets), len(genes))),
        }
        errors.update(aligned_errors(zero, measured, ['zero']))
        if old.is_dir():
            # Historical pilot forecasts were saved separately by library. Re-form the same weighted output.
            previous = {}
            local_names = (*METHODS, 'cell_median', 'binomial', 'fixed_binomial')
            coverage = receipt['coverage']
            total = np.array([sum(coverage[t].values()) for t in targets])
            for s in sorted(receipt['controls']):
                with np.load(old / ('h1_depth_' + s + '.npz')) as b:
                    ix = np.ix_(
                        indices(b['targets'].tolist(), targets), indices(b['genes'].tolist(), genes)
                    )
                    weights = np.array([coverage[t].get(s, 0) for t in targets]) / total
                    for m in local_names:
                        contribution = weights[:, None] * b[m][ix]
                        previous[m] = previous.get(m, 0.0) + contribution
            previous.update(targets=bank['targets'], genes=bank['genes'])
            errors.update(
                {'separate_' + m: e for m, e in aligned_errors(previous, measured, local_names).items()}
            )
        else:
            with np.load(old) as b:
                old_methods = [m for m in b.files if m not in ('targets', 'genes', 'n', 'unchanged')]
                errors.update(
                    {'separate_' + m: e for m, e in aligned_errors(b, measured, old_methods).items()}
                )
        rng = np.random.default_rng(77432)
        draws = rng.integers(len(targets), size=(20000, len(targets)))
        metrics = {}
        for m, e in errors.items():
            diff = e - errors['pooled_resampled']
            metrics[m] = dict(
                mae=float(e.mean()),
                benefit_of_pooled=float(diff.mean()),
                ci95=np.quantile(diff[draws].mean(1), [0.025, 0.975]).tolist(),
                wins=int((diff > 0).sum()),
                ties=int((diff == 0).sum()),
                per_target_mae=dict(zip(targets, e.tolist())),
            )
        dump(
            out,
            dict(
                genes=len(genes),
                targets=targets,
                methods=metrics,
                forecast_sha256=file_hash(forecasts),
                observed_sha256=receipt['observed_sha256'],
                registration_sha256=file_hash(spec),
            ),
        )
        print({m: round(e['mae'], 7) for m, e in metrics.items()}, flush=True)


def predict(genes, library, out):
    """Make a pooled readout forecast on a common gene axis from normalized CSR control matrices."""
    names = genes.read_text().splitlines()
    if not names or len(set(names)) != len(names) or any(not name.strip() for name in names):
        raise ValueError('Expected unique nonempty gene symbols')
    controls, counts = {}, {}
    for label, source, n in library:
        label = str(int(label))
        if label in controls or int(n) <= 0:
            raise ValueError('Expected unique integer library labels and positive group sizes')
        cells = sparse.load_npz(source).tocsr().astype(float)
        cells.sum_duplicates()
        cells.eliminate_zeros()
        if (
            cells.shape[1] != len(names)
            or cells.shape[0] < 1
            or not np.isfinite(cells.data).all()
            or np.any(cells.data < 0)
        ):
            raise ValueError('Expected nonnegative normalized control cells on the shared gene axis')
        controls[label], counts[label] = cells, [int(n)]
    bank = pooled_forecasts(controls, counts)
    np.savez_compressed(
        out,
        genes=names,
        libraries=list(controls),
        samples=[v[0] for v in counts.values()],
        unchanged=np.zeros(len(names)),
        **{m: v[0] for m, v in bank.items()},
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='command', required=True)
    for command, names in [
        ('freeze', ('source', 'assignments', 'panel', 'out')),
        ('score', ('forecasts', 'observed', 'old', 'observed_counts', 'spec', 'out')),
    ]:
        c = sub.add_parser(command)
        for n in names:
            c.add_argument(n, type=Path)
        if command == 'freeze':
            c.add_argument('--normalizer', type=int, default=53912)
    new = sub.add_parser('predict', description=predict.__doc__)
    new.add_argument('genes', type=Path)
    new.add_argument('out', type=Path)
    new.add_argument(
        '--library',
        nargs=3,
        metavar=('INTEGER_SUFFIX', 'CONTROL_CSR_NPZ', 'PLANNED_TARGET_CELLS'),
        action='append',
        required=True,
    )
    args = vars(cli.parse_args())
    {'freeze': freeze, 'score': score, 'predict': predict}[args.pop('command')](**args)
