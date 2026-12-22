"""Participant-level margins when each person gets their own best rival."""
import numpy as np


def summarize(own, best):
    """Last axis indexes participants. A tie is excluded from the positive count."""
    difference = best - own
    return dict(median=np.median(100*difference/best, axis=-1),
                mean_gain=100*difference.sum(axis=-1)/best.sum(axis=-1),
                positive_pct=100*(difference > 0).mean(axis=-1),
                at2_pct=100*(100*difference >= 2*best).mean(axis=-1),
                at5_pct=100*(100*difference >= 5*best).mean(axis=-1))


def compare(own, rivals, draws=65536):
    if (own.ndim != 1 or len(own) < 2 or rivals.ndim != 2 or len(rivals) != len(own)
            or not rivals.size or not np.isfinite(own).all() or not np.isfinite(rivals).all()
            or own.min() < 0 or rivals.min() <= 0 or draws < 64):
        raise ValueError('Require matching finite participant losses and positive rival losses')
    n = len(own)
    best = rivals.min(1)
    common = rivals[:, rivals.mean(0).argmin()]
    if np.any(best > common):
        raise ArithmeticError('Personal minimum exceeds common comparator')
    personal = 100*(best-own)/best
    point = summarize(own, best)
    q25, q75 = np.quantile(personal, [.25, .75])
    report = dict(n=n, q25=q25, q75=q75, minimum=personal.min(), **point,
                  common_median=summarize(own, common)['median'])
    for k, label in [('positive_pct','wins'), ('at2_pct','at2'), ('at5_pct','at5')]:
        report[label] = round(n*point[k]/100)

    omit = np.broadcast_to(np.arange(n), (n,n))[~np.eye(n,dtype=bool)].reshape(n,n-1)
    omitted = summarize(own[omit], best[omit])
    rng = np.random.default_rng(531)
    simulations = {k:np.empty(draws) for k in point}
    for start in range(0, draws, 2048):
        ids = rng.integers(n, size=(min(2048, draws-start), n))
        estimates = summarize(own[ids], best[ids])
        for k, values in estimates.items():
            simulations[k][start:start+len(ids)] = values
        if start == 0:
            # Rebuild the first 64 draws straight from the original rival rows.
            for j, people in enumerate(ids[:64]):
                lower = np.array([np.min(rivals[i]) for i in people])
                gain = 100*(1-own[people]/lower)
                independent = [np.median(gain), 100*(1-own[people].sum()/lower.sum()),
                               100*np.mean(own[people]<lower),
                               100*np.mean(100*own[people] <= 98*lower),
                               100*np.mean(100*own[people] <= 95*lower)]
                np.testing.assert_allclose([v[j] for v in estimates.values()], independent,
                                           rtol=0., atol=1e-10)
    intervals = {}
    for k, values in simulations.items():
        row = dict(point=point[k], min_omitted=omitted[k].min(), max_omitted=omitted[k].max())
        for label, alpha in [('95',.025),('97_5',.0125),('99_375',.003125)]:
            row['lo'+label], row['hi'+label] = np.quantile(values,[alpha,1-alpha])
        intervals[k] = row
    return report, intervals
