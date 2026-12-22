"""Enumerate whole-sample resampling for the previously disclosed protein retention benchmark."""
from collections import Counter
from itertools import product
import json

import numpy as np


def compare_donors(genes, forecasts, observed, names, nominee):
    n = observed.shape[1]
    if n != 3 or len(names) != len(set(names)) or not np.isfinite(forecasts).all():
        raise ValueError('Expected the original three physical samples and complete forecasts')
    if observed.shape[0] != len(genes) or forecasts.shape != (len(genes), len(names)):
        raise ValueError('Inconsistent gene or method axis')
    who = names.index(nominee)
    others = np.delete(np.arange(len(names)), who)
    plans = Counter(tuple(sorted(draw)) for draw in product(range(n), repeat=n))
    outcomes = []
    balanced = None
    wins = ties = 0
    for selected, multiplicity in sorted(plans.items()):
        # A protein can be missing in a particular donor. Recompute the original
        # finite-sample mean and then give each represented gene equal weight.
        values = observed[:, selected]
        count = np.isfinite(values).sum(axis=1)
        keep = count > 0
        if not keep.any():
            raise ValueError('A physical draw has no measured proteins')
        target = np.nansum(values[keep], axis=1) / count[keep]
        labels, group, per_gene = np.unique(genes[keep], return_inverse=True, return_counts=True)
        summed = np.zeros((len(labels), len(names)))
        np.add.at(summed, group, np.abs(forecasts[keep] - target[:, None]))
        errors = (summed / per_gene[:, None]).mean(axis=0)
        best = others[np.argmin(errors[others])]
        margin = float(errors[best] - errors[who])
        if selected == tuple(range(n)):
            balanced = dict(zip(names, errors.tolist(), strict=True))
        wins += multiplicity * (margin > 1e-12)
        ties += multiplicity * (abs(margin) <= 1e-12)
        outcomes.append(dict(sample_indices=selected, multiplicity=multiplicity, measured_genes=len(labels),
                             rank=int(1 + (errors < errors[who] - 1e-12).sum()), best_rival=names[best],
                             native_mae=float(errors[who]), rival_mae=float(errors[best]), margin=margin))
    return dict(ordered_draws=n**n, strict_win_draws=wins, tied_draws=ties, compositions=outcomes,
                original_method_mae=balanced)


def worker(packet):
    with np.load(packet, allow_pickle=False) as b:
        names = b['names'].tolist()
        return {key: compare_donors(b['genes'][keep], b['forecasts'][keep], b['observed'][keep], names,
                                    b['nominee'].item())
                for key, keep in [('all', np.ones(len(b['genes']), dtype=bool)), ('covered', b['covered'])]}


if __name__ == '__main__':
    import io
    import sys

    with io.BytesIO(sys.stdin.buffer.read()) as packet:
        print(json.dumps(worker(packet), allow_nan=False))
