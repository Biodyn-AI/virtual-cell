"""Measure paired incremental value in repeat-acquisition drug forecasts."""

import numpy as np


def compare_errors(truth, forecasts, names, families, compounds, comparisons, contests,
                   draws=8192, seed=50216):
    truth = np.asarray(truth, float)
    values = np.asarray(forecasts, float)
    if (values.shape != (len(truth), len(names)) or len(set(names)) != len(names)
            or len(families) != len(truth) or len(compounds) != len(truth)
            or not len(truth) or not np.isfinite(values).all() or not np.isfinite(truth).all()):
        raise ValueError("Expected complete, aligned measurements and named predictions")
    loss = np.abs(values - truth[:, None])
    family_ids, fi = np.unique(families, return_inverse=True)
    drugs, di = np.unique(compounds, return_inverse=True)
    rows = [np.flatnonzero(fi == j) for j in range(len(family_ids))]
    by_family = np.stack([loss[g].mean(axis=0) for g in rows])
    mean = by_family.mean(axis=0)
    rng = np.random.default_rng(seed)
    nf, nd = len(family_ids), len(drugs)
    fw = rng.multinomial(nf, np.full(nf, 1 / nf), draws)
    dw = rng.multinomial(nd, np.full(nd, 1 / nd), draws)
    family_boot = fw @ by_family / nf
    crossed = np.zeros_like(family_boot)
    total = np.zeros(draws)
    # An unrepresented family has zero weight in a crossed draw. Renormalize
    # after omissions so each represented family retains equal original weight.
    for i, group in enumerate(rows):
        for start in range(0, draws, 256):
            section = slice(start, start + 256)
            weight = dw[section][:, di[group]]
            mass = weight.sum(axis=1)
            crossed[section] += ((weight @ loss[group]) *
                                 (fw[section, i] / np.maximum(mass, 1))[:, None])
            total[section] += fw[section, i] * (mass > 0)
    valid = total > 0
    crossed = crossed[valid] / total[valid, None]

    def advantage(candidate, opponents):
        i = names.index(candidate)
        j = [names.index(name) for name in opponents]
        # Reselect the best competing forecast within each resample.
        def interval(sample):
            return np.quantile(sample[:, j].min(axis=1) - sample[:, i], [.025, .975]).tolist()
        return dict(observed=float(mean[j].min() - mean[i]), family_95=interval(family_boot),
                    crossed_95=interval(crossed))

    return dict(measured=len(truth), families=nf, compounds=nd, draws=draws,
                valid_crossed=int(valid.sum()), seed=seed, mae=dict(zip(names, mean.tolist())),
                rank={name: 1 + int((mean < mean[i]).sum()) for i, name in enumerate(names)},
                advantages={key: advantage(a, [b]) for key, a, b in comparisons},
                strongest={key: advantage(a, others) for key, (a, others) in contests.items()})
