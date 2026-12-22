"""Transfer source chemical co-sensitivity patterns to a distinct human-cell assay."""

import argparse
import io
import warnings
import sys
import numpy as np
from scipy.linalg import eigh
from sklearn.ensemble import ExtraTreesRegressor

from repeat_drug import bank, learn_blend, regress, train as fit_prior_rule


def column_correlations(x, col):
    good = np.isfinite(x) & np.isfinite(col[:, None])
    n = good.sum(0)
    count = np.maximum(n, 1)
    z = np.where(good, x, 0.0)
    t = np.where(good, col[:, None], 0.0)
    sz = z.sum(0)
    st = t.sum(0)
    cov = (z * t).sum(0) - sz * st / count
    size = np.sqrt(
        np.maximum(0, (z * z).sum(0) - sz * sz / count)
        * np.maximum(0, (t * t).sum(0) - st * st / count)
    )
    return (
        np.divide(cov, size, out=np.zeros_like(cov), where=(size > 1e-8) & (n >= 20))
        * n
        / (n + 10.0),
        n,
    )


def source_links(x, anchor, train):
    """Reward an association only when its target was measured in another source."""
    x = x[train].astype(float)
    out = np.zeros((len(anchor), x.shape[1], x.shape[2]))
    for j, k in enumerate(anchor):
        for site in range(x.shape[2]):
            corr = []
            support = []
            for other in range(x.shape[2]):
                if other == site:
                    continue
                rho, n = column_correlations(x[:, :, site], x[:, k, other])
                corr.append(rho)
                support.append(n >= 20)
            support = np.asarray(support)
            num = support.sum(0)
            out[j, :, site] = np.divide(
                np.sum(corr, axis=0), num, out=np.zeros(x.shape[1]), where=num > 0
            )
    return out


def preprocess(d):
    ref = d["ref_fingerprints"].astype(float)
    x = d["fingerprints"].astype(float)
    center = np.nanmedian(ref, axis=0)
    sd = np.maximum(np.nanstd(ref, axis=0), 0.02)

    def standard(curves):
        return np.nan_to_num(np.clip((curves - center) / sd, -6, 6)).reshape(
            len(curves), -1
        )

    z = standard(x)
    r = standard(ref)
    nz = np.isfinite(ref).sum(0).reshape(-1) >= 20
    z = z[:, nz]
    r = r[:, nz]
    links = source_links(ref, d["anchor_indices"], np.ones(len(ref), bool))
    relevance = links.reshape(len(links), -1)[:, nz]
    # The low-rank basis is estimated only on source reference families.
    gram = r @ r.T / len(r.T)
    vals, vecs = eigh(gram, subset_by_index=[len(r) - 24, len(r) - 1])
    pcs = z @ r.T @ vecs[:, ::-1] / (len(r.T) * np.maximum(vals[::-1], 1e-5))
    return z, pcs, relevance


def standard(x, t):
    return np.nan_to_num(
        np.clip(
            (x - np.nanmedian(x[t], 0)) / np.maximum(np.nanstd(x[t], 0), 0.02),
            -8.0,
            8.0,
        )
    )


def kernel_rows(x, t, q):
    return x[t] @ x[t].T / x.shape[1], x[q] @ x[t].T / x.shape[1]


def prediction_bank(d, z, pcs, relevance, t, q, measured):
    curves = d["curves"].astype(float)
    y = d["observed_train"].astype(float)
    ix = d["pilot_indices"]
    tissue = d["tissues"]
    original = bank(curves, y, measured, tissue, t, q, ix)
    allrows = np.arange(len(y))
    # Fit the low-dimensional anchor including paid sentinel measurements independently per target.
    anchor_pred = np.zeros_like(y)
    p = standard(measured, t)
    labels = tissue[:, None] == np.unique(tissue[t])[None, :]
    for j in range(len(y.T)):
        narrow = np.c_[
            standard(curves[:, j].reshape(len(y), -1), t) * 0.45, p, labels * 0.7
        ]
        k, c = kernel_rows(narrow, t, allrows)
        anchor_pred[:, j] = regress(k, c, y[t, j : j + 1], 0.85)[:, 0]
    resid = y[t] - anchor_pred[t]
    original["curve_and_local_pilots"] = anchor_pred[q]
    global_k, global_q = kernel_rows(z, t, q)
    pilot_k, pilot_q = kernel_rows(np.c_[p, labels], t, q)
    for penalty in (0.12, 0.8, 4.0):
        original["wide_ridge_" + str(penalty)] = regress(
            global_k + 1.5 * pilot_k, global_q + 1.5 * pilot_q, y[t], penalty
        )
        original["wide_residual_" + str(penalty)] = anchor_pred[q] + regress(
            global_k, global_q, resid, penalty
        )
    sq = np.maximum(
        0, (z[t] ** 2).mean(1)[:, None] + (z[t] ** 2).mean(1)[None, :] - 2 * global_k
    )
    qs = np.maximum(
        0, (z[q] ** 2).mean(1)[:, None] + (z[t] ** 2).mean(1)[None, :] - 2 * global_q
    )
    original["wide_rbf"] = anchor_pred[q] + regress(
        np.exp(-sq / 1.5), np.exp(-qs / 1.5), resid, 0.5
    )
    pc = np.c_[standard(pcs, t), p]
    for components in (6, 15, 24):
        k, c = kernel_rows(np.c_[pc[:, :components], p], t, q)
        original[f"lowrank_{components}"] = anchor_pred[q] + regress(k, c, resid, 1.0)
    full = np.c_[pc, standard(curves[..., 0].reshape(len(y), -1), t), labels]
    forest = ExtraTreesRegressor(
        n_estimators=100,
        min_samples_leaf=4,
        max_features=0.65,
        random_state=811,
        n_jobs=1,
    )
    imputed = np.where(np.isfinite(resid), resid, np.nanmedian(resid, axis=0))
    original["wide_trees"] = anchor_pred[q] + forest.fit(full[t], imputed).predict(
        full[q]
    )
    for name in ("cross_screen", "supervised"):
        for amount in (12, 48):
            model = np.zeros((len(q), y.shape[1]))
            for j in range(y.shape[1]):
                strength = (
                    abs(relevance[j])
                    if name == "cross_screen"
                    else abs(column_correlations(z[t], y[t, j])[0])
                )
                # Weight a compact bank of probes by their reproducible connection to the protein/drug phenotype.
                chosen = np.argsort(-strength, kind="stable")[:amount]
                weights = strength[chosen] ** 2
                weights = weights / np.maximum(np.sum(weights), 1e-10)
                fixed = z[:, chosen] * np.sqrt(weights)
                pk = fixed[t] @ fixed[t].T + 0.20 * global_k
                cq = fixed[q] @ fixed[t].T + 0.20 * global_q
                model[:, j] = (
                    anchor_pred[q, j] + regress(pk, cq, resid[:, j : j + 1], 0.7)[:, 0]
                )
            original[f"{name}_{amount}"] = model
    return {k: np.clip(v, 0, 1) for k, v in original.items()}


def forecast(d):
    import hashlib

    z, pcs, relevance = preprocess(d)
    y = d["observed_train"].astype(float)
    h = np.flatnonzero(d["training"])
    q = np.flatnonzero(~d["training"])
    p = d["pilot_observed"].astype(float)
    fold = np.array(
        [
            int(hashlib.sha256(i.encode()).hexdigest()[:10], 16) % 4
            for i in d["families"][h]
        ]
    )
    oof = {}
    for i in range(4):
        estimates = prediction_bank(d, z, pcs, relevance, h[fold != i], h[fold == i], p)
        for k, v in estimates.items():
            oof.setdefault(k, np.full_like(y, np.nan))[h[fold == i]] = v
    pred = prediction_bank(d, z, pcs, relevance, h, q, p)
    shuffled = p.copy()
    for group in np.unique(d["tissues"][q]):
        loc = q[d["tissues"][q] == group]
        if len(loc) > 1:
            shuffled[loc] = p[np.roll(loc, 1)]
    swap = prediction_bank(d, z, pcs, relevance, h, q, shuffled)
    hist = np.where(d["score_mask"][h], y[h], np.nan)
    tested = ~np.isin(np.arange(y.shape[1]), d["pilot_indices"])
    generic = [k for k in pred if not k.startswith("cross_screen")]
    risks = np.array([np.nanmean(abs(hist - oof[k][h]), axis=0) for k in generic])
    risks[:, ~tested] = 0
    best = np.argsort(risks, axis=0)

    def get(bankd, ids, names):
        vals = np.stack([bankd[k] for k in names])
        return np.mean([vals[j, :, np.arange(vals.shape[2])].T for j in ids], axis=0)

    for forecasts in (oof, pred, swap):
        forecasts["selected_generic"] = get(forecasts, best[:1], generic)
        forecasts["top3_generic"] = get(forecasts, best[:3], generic)
    sel = np.array(
        [
            np.nanmean(abs(hist - oof[k][h]), axis=0)
            for k in ("cross_screen_12", "cross_screen_48")
        ]
    )
    sel[:, ~tested] = 0
    choice = np.argmin(sel, axis=0)[None]
    for forecasts in (oof, pred, swap):
        forecasts["chemical_consensus"] = get(
            forecasts, choice, ["cross_screen_12", "cross_screen_48"]
        )
        forecasts["equal_consensus_mix"] = 0.5 * (
            forecasts["top3_generic"] + forecasts["chemical_consensus"]
        )
    for k, target in (
        ("consensus_transfer", "chemical_consensus"),
        ("no_consensus", "supervised_48"),
    ):
        weight = np.zeros(len(y.T))
        weight[tested] = learn_blend(
            hist[:, tested],
            oof["top3_generic"][h][:, tested],
            oof[target][h][:, tested],
        )
        for forecasts in (pred, swap):
            generic_f = forecasts["top3_generic"]
            forecasts[k] = generic_f + weight * (forecasts[target] - generic_f)
    for name, values in fit_prior_rule(d).items():
        if name not in pred:
            pred["prior_" + name] = values
    return dict(
        names=np.array(list(pred)),
        values=np.array(list(pred.values()), dtype="f4"),
        swapped=swap["consensus_transfer"].astype("f4"),
        families=d["families"][q],
        models=d["models"][q],
        tissues=d["tissues"][q],
        drugs=d["drug_ids"],
        eligible=d["score_mask"][q],
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("inputs")
    a.add_argument("output")
    args = a.parse_args()
    with (
        warnings.catch_warnings(),
        np.load(
            io.BytesIO(sys.stdin.buffer.read()) if args.inputs == "-" else args.inputs
        ) as f,
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        predictions = forecast(dict(f))
    if args.output == "-":
        stream = io.BytesIO()
        np.savez_compressed(stream, **predictions)
        sys.stdout.buffer.write(stream.getvalue())
    else:
        np.savez_compressed(args.output, **predictions)
