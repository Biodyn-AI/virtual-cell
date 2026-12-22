"""Compare gene-specific isoform curvature with shifts of the same size."""
import numpy as np


def input_groups(mean_survival, initial, n_starts):
    def tertile(values):
        boundaries = np.quantile(values, [1/3, 2/3])
        return np.searchsorted(boundaries, values, side="right")
    return 6*tertile(mean_survival) + 2*tertile(initial) + (n_starts >= 3)


def correction_controls(base, initial, factor, groups):
    group_factor = np.empty_like(factor)
    for label in np.unique(groups):
        members = groups == label
        group_factor[members] = np.mean(factor[members])
    return dict(mean_rate=base, gene_specific=np.clip(base+initial*factor, 0, 1),
                group=np.clip(base+initial*group_factor, 0, 1),
                common=np.clip(base+initial*np.mean(factor), 0, 1))


def permutation_maes(base, initial, factor, groups, observed, draws, seed):
    """Permute among the full outcome-blind cohort, then score the measurable genes."""
    rng = np.random.default_rng(seed)
    indices = [np.flatnonzero(groups == label) for label in np.unique(groups)]
    measured = np.isfinite(observed)
    if not measured.any():
        raise ValueError("No measured receiving gene")
    errors = np.empty(draws)
    for start in range(0, draws, 128):
        n = min(128, draws-start)
        shuffled = np.empty((n, len(factor)))
        for rows in indices:
            order = np.argsort(rng.random((n, len(rows))), axis=1)
            shuffled[:, rows] = factor[rows][order]
        predictions = np.clip(base[measured] + initial[measured]*shuffled[:, measured], 0, 1)
        errors[start:start+n] = np.abs(predictions-observed[measured]).mean(axis=1)
    return errors
