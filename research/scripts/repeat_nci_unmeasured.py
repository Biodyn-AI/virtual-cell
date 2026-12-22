"""Estimate unmeasured NCI combination growth from single drugs and other combinations."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from repeat_matrix_monotherapy import expected_growth


def physical_split(frame, query):
    """Exclude any test line and pair already observed together in the archive."""
    keys = pd.MultiIndex.from_frame(frame[["line", "pair"]])
    return ~(query & keys.isin(keys[~query]))


def observed_inputs(frame):
    a = frame.a1.to_numpy()
    b = frame.b1.to_numpy()
    limited = expected_growth(a, b)
    return pd.DataFrame({
        "a_low": frame.a0, "a": a, "a_high": frame.a2,
        "b_low": frame.b0, "b": b, "b_high": frame.b2,
        "dose_a": frame.dose_a, "dose_b": frame.dose_b,
        "nci": limited, "minimum": np.minimum(a, b),
        "product": a*b/100, "additive": np.maximum(-100, a+b-100),
    }, index=frame.index)


def historical_features(frame, prior):
    """Summarize growth and departures from independence in other measured grids."""
    history = frame.loc[prior, ["pair", "line", "date", "first", "second", "response"]].copy()
    baseline = expected_growth(frame.a1.to_numpy(), frame.b1.to_numpy())
    history["residual"] = history.response - baseline[prior]
    pooled = pd.concat([
        history[["line", "response", "residual", name]].rename(columns={name: "agent"})
        for name in ("first", "second")
    ], ignore_index=True)
    stats = {}
    for key in ("pair", "line", "date"):
        grouped = history.groupby(key, sort=False)
        stats[key+"_growth"] = frame[key].map(grouped.response.median()).fillna(100.)
        stats[key+"_offset"] = frame[key].map(grouped.residual.median()).fillna(0.)
        stats[key+"_n"] = frame[key].map(grouped.size()).fillna(0.)
    for keys, label in [(["agent"], ""), (["line", "agent"], "cell_")]:
        summary = pooled.groupby(keys, sort=False).agg(
            growth=("response", "median"), offset=("residual", "median"), n=("response", "size"))
        for axis, name in (("a", "first"), ("b", "second")):
            index = frame[name] if not label else pd.MultiIndex.from_arrays([frame.line, frame[name]])
            joined = summary.reindex(index)
            for column, default in (("growth", 100.), ("offset", 0.), ("n", 0.)):
                stats[label+axis+"_"+column] = joined[column].fillna(default).to_numpy()
    return pd.DataFrame(stats, index=frame.index)


def effective_activity(frame, prior):
    """Infer an agent's effective growth from other experiments on the same line.

    When the partner leaves at least three quarters of net growth, independent
    inhibition gives a stable inverse. Net loss uses the stronger agent's response
    under the NCI convention. Summaries are formed across partners and within date.
    """
    n = len(frame)
    partner = np.r_[frame.b1, frame.a1]
    direct = np.r_[frame.a1, frame.b1]
    exposed = np.tile(prior, 2) & (partner >= 75.)
    growth = np.tile(frame.response.to_numpy(), 2)[exposed]
    activity = np.where(growth < 0, growth, growth * 100 / np.minimum(100., partner[exposed]))
    identifiers = pd.DataFrame({
        "line": np.tile(frame.line.to_numpy(), 2),
        "drug": np.r_[frame["first"], frame["second"]],
        "dose": np.r_[frame.dose_a, frame.dose_b],
        "date": np.tile(frame.date.to_numpy(), 2),
    })
    records = identifiers.loc[exposed].assign(activity=activity, mono=direct[exposed])
    values = {}
    estimate = direct
    for keys, label, shrink in [
        (["line", "drug", "dose"], "across_dates", 5.),
        (["line", "drug", "dose", "date"], "same_date", 3.),
    ]:
        summary = records.groupby(keys, sort=False).agg(
            growth=("activity", "median"), mono=("mono", "median"),
            spread=("activity", "std"), n=("activity", "size"))
        matched = summary.reindex(pd.MultiIndex.from_frame(identifiers[keys]))
        count = matched.n.fillna(0.).to_numpy()
        observed = matched.growth.to_numpy()
        center = np.where(count > 0, observed, estimate)
        estimate = (count*center + shrink*estimate) / (count + shrink)
        values[label+"_n"] = count
        values[label+"_activity"] = center
        values[label+"_spread"] = matched.spread.fillna(0.).to_numpy()
        values[label+"_mono"] = np.where(count > 0, matched.mono.to_numpy(), direct)
    values["effective"] = estimate
    features = {side+"_"+name: value[j*n:(j+1)*n] for name, value in values.items()
                for j, side in enumerate(("a", "b"))}
    features["activity_growth"] = expected_growth(estimate[:n], estimate[n:])
    return pd.DataFrame(features, index=frame.index)


def components(frame, prior, baseline, *, by_partner=True, robust=True):
    """Fit regularized shared effects using only labeled rows of the source archive.

    A cell's response to a compound recurs with different partners. Use one effect for
    that cell and compound in both orientations. Weight it by the growth left under
    the other compound. Independent activity predicts a lower marginal contribution
    when the partner has already stopped growth.
    """
    y = frame.response.to_numpy()[prior] - baseline[prior]
    if not np.isfinite(y).all():
        raise ValueError("Missing growth in calibration rows")
    groups = []
    for key, columns, penalty in [
        ("cell", ["line"], 12.), ("pair", ["pair"], 3.),
        ("cell_date", ["line", "date"], 6.),
    ]:
        index = pd.MultiIndex.from_frame(frame[columns])
        code, levels = index.factorize(sort=False)
        groups.append((key, code, len(levels), penalty))

    n = len(frame)
    agents = np.r_[frame["first"], frame["second"]]
    cells = np.tile(frame.line.to_numpy(), 2)
    both, levels = pd.MultiIndex.from_arrays([cells, agents]).factorize(sort=False)
    partner = np.r_[frame.b1, frame.a1]
    weight = np.clip(partner / 100, .15, 1.) if by_partner else np.ones(2*n)
    source = np.tile(prior, 2)
    effect = np.zeros(len(levels))
    fitted = np.zeros(len(y))
    contributions = {key: np.zeros(n) for key, *_ in groups}
    contributions["cell_agent"] = np.zeros(n)
    for iteration in range(12):
        # Robust reweighting limits the influence of occasional large assay excursions.
        precision = np.ones_like(y)
        if robust and iteration:
            precision = 8. / np.maximum(8., np.abs(y-fitted))
        for key, code, size, penalty in groups:
            c = code[prior]
            residual = y - fitted + contributions[key][prior]
            totals = np.bincount(c, weights=precision*residual, minlength=size)
            mass = np.bincount(c, weights=precision, minlength=size)
            expanded = (totals / (mass+penalty))[code]
            fitted += (expanded-contributions[key])[prior]
            contributions[key] = expanded

        # The two sides share coefficients, so use a damped simultaneous update.
        c = both[source]
        old = effect[c] * weight[source]
        residual = np.tile(y-fitted, 2) + old
        q = np.tile(precision, 2)
        totals = np.bincount(c, weights=q*weight[source]*residual, minlength=len(effect))
        mass = np.bincount(c, weights=q*weight[source]**2, minlength=len(effect))
        effect = .25*effect + .75*totals/(mass+4.)
        expanded = (effect[both]*weight).reshape(2, n).sum(axis=0)
        fitted += (expanded-contributions["cell_agent"])[prior]
        contributions["cell_agent"] = expanded
    return pd.DataFrame(contributions, index=frame.index)


def split_fold(frame, divisor, salt):
    """Assign the same fold to every row from a physical combination plate."""
    keys = frame.experiment + "/" + frame.plate
    return keys.map({k: int(hashlib.sha256((salt+k).encode()).hexdigest()[:16], 16) % divisor
                     for k in keys.unique()}).to_numpy()


def features(frame, prior):
    """Reserve each calibration plate in turn when constructing training features."""
    raw = observed_inputs(frame)
    result = []
    fold = split_fold(frame, 4, 'nci-archive-feature-')
    for test in [prior & (fold == i) for i in range(4)] + [~prior]:
        training = prior & ~test
        historical = historical_features(frame, training)
        baseline = raw.nci.to_numpy()
        correction = components(frame, training, baseline)
        simpler = components(frame, training, baseline, by_partner=False)
        activity = effective_activity(frame, training)
        full = pd.concat([raw, historical, activity, correction.add_prefix("adjusted_"),
                          simpler.add_prefix("constant_")], axis=1)
        full["physical"] = baseline + correction.sum(axis=1)
        full["unweighted"] = baseline + simpler.sum(axis=1)
        result.append(full.loc[test])
    return pd.concat(result).loc[frame.index]


def prepare(root, site, trial):
    frame = pd.read_pickle(root / f"{site}_masked.pkl")
    if trial:
        frame = frame.loc[~frame.newplate].copy()
        query = split_fold(frame, 6, 'nci-archive-design-') == 0
        frame["newplate"] = query
        frame = frame.loc[physical_split(frame, query)].copy()
    frame = frame.reset_index(drop=True)
    prior = ~frame.newplate.to_numpy()
    x = features(frame, prior)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Nonfinite input matrix")
    prefix = "development" if trial else "held"
    dest = root / prefix
    dest.mkdir(exist_ok=True)
    roster = frame.loc[~prior, ["center", "line", "pair", "date", "experiment", "plate",
                                "first", "second"]].copy()
    roster.to_csv(dest/f"{site}_roster.csv.gz", index=False)
    np.savez_compressed(dest/f"{site}_inputs.npz", features=x.columns.to_numpy(str),
                        x=x.loc[prior].to_numpy(), q=x.loc[~prior].to_numpy(),
                        y=frame.loc[prior, "response"].to_numpy(), ids=frame.loc[~prior, "center"],
                        training_ids=frame.loc[prior, "center"].to_numpy())
    if trial:
        np.save(dest/f"{site}_truth.npy", frame.loc[~prior, "response"].to_numpy())
    print(site, prefix, prior.sum(), (~prior).sum(), x.shape, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("site", choices=["FF", "FG"])
    parser.add_argument("--development", action="store_true")
    options = parser.parse_args()
    prepare(options.root, options.site, options.development)
