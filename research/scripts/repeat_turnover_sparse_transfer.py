"""Transfer single-peptide turnover measurements from four archived human studies."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_sparse_model import HISTORICAL, fold
from repeat_turnover_timed import safe_logit, summarize_genes
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def thin(rows):
    observed = rows[np.isfinite(rows.direct)].copy()
    observed["gene"] = observed.gene.str.strip().str.upper()
    observed["choice"] = [
        fold(str(g) + "/" + str(s)) for g, s in zip(observed.gene, observed.sequence)
    ]
    chosen = observed.sort_values(
        ["gene", "physical", "choice", "sequence"]
    ).drop_duplicates(["gene", "physical"])
    return chosen.groupby("gene").direct.mean()


def history(root):
    donor = {}
    for i, site in enumerate(HISTORICAL):
        h = root.parent / (
            "2026-12-07-repeat-turnover"
            if i < 2
            else "2026-12-07-repeat-turnover-external"
        )
        with (
            np.load(h / f"{site}_local.npz") as z,
            np.load(h / f"{site}_truth.npz") as t,
        ):
            target = summarize_genes(z, 6, t)
        with np.load(root / "history" / f"{site}_early_peptides.npz") as f:
            early = thin(
                pd.DataFrame(
                    {k: f[k] for k in ("gene", "physical", "sequence", "direct")}
                )
            )
        late = pd.Series(target["late"], index=target["gene"])
        matched = pd.concat(
            [early.rename("early"), late.rename("late")], axis=1, join="inner"
        ).dropna()
        donor[site] = {
            str(k): (float(v.early), float(v.late)) for k, v in matched.iterrows()
        }
    return donor


def transfer_features(genes, early, archives, excluded=None):
    e = np.asarray(early, float)
    kinetic = e**4
    derived = {}
    observations = []
    for site, lookup in archives.items():
        p = np.array(
            [
                lookup.get(str(g), (np.nan, np.nan))
                if site != excluded
                else (np.nan, np.nan)
                for g in genes
            ]
        )
        ok = np.isfinite(p).all(1)
        initial = np.where(ok, p[:, 0], e)
        late = np.where(ok, p[:, 1], kinetic)
        adjusted = expit(safe_logit(late) + safe_logit(e) - safe_logit(initial))
        adjusted = np.where(ok, adjusted, kinetic)
        derived[site + "/direct"] = np.where(ok, late, np.nan)
        derived[site + "/odds"] = np.where(ok, adjusted, np.nan)
        observations.append(
            (
                np.mean(ok),
                np.median(abs(e - initial)),
                site,
                np.c_[initial, late, adjusted, ok],
            )
        )
    # Rank donors by early-distribution distance rather than teaching the regressor a target-site identity.
    blocks = [
        v[3]
        for v in sorted(observations, key=lambda t: (-t[0], t[1], t[2]))
        if v[2] != excluded
    ]
    while len(blocks) < len(archives):
        blocks.append(np.c_[e, kinetic, kinetic, np.zeros(len(e))])
    x = np.column_stack(
        [
            e,
            kinetic,
            safe_logit(e),
            np.full(len(e), np.median(e)),
            np.full(len(e), np.ptp(np.quantile(e, [0.25, 0.75]))),
            *blocks,
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for tag in ("direct", "odds"):
            actual = np.nanmedian(
                np.column_stack(
                    [v for k, v in derived.items() if k.endswith("/" + tag)]
                ),
                axis=1,
            )
            derived["combined/" + tag] = np.where(np.isfinite(actual), actual, kinetic)
    return x, {k: np.where(np.isfinite(v), v, kinetic) for k, v in derived.items()}


def build_reference(root):
    archives = history(root)
    features = []
    labels = []
    sites = []
    codes = []
    for lab, lookup in archives.items():
        genes = np.array(list(lookup))
        pairs = np.array(list(lookup.values()))
        x, _ = transfer_features(genes, pairs[:, 0], archives, excluded=lab)
        features.append(x)
        labels.append(pairs[:, 1])
        sites.extend([lab] * len(x))
        codes.extend(genes)
    return (
        archives,
        np.vstack(features),
        np.concatenate(labels),
        np.asarray(sites),
        np.asarray(codes),
    )


def execute(root, site, roster, reference, weights=None):
    archives, hx, hy, lab, gene = reference
    tag = site + "_" + roster
    p = root / "models"
    with np.load(p / (tag + "_features.npz")) as z:
        ids = z["ids"]
        train = z["train_gene"]
        y = z["train_y"]
        e = z["train_raw"] ** 0.25
        q = z["query_raw"] ** 0.25
    # Joint early features preserve a uniform ordering of historical studies within this receiving site.
    vector, baselines = transfer_features(np.r_[train, ids], np.r_[e, q], archives)
    tx = vector[: len(y)]
    qx = vector[len(y) :]
    models = {}
    for name, pred in baselines.items():
        models["history/" + name] = np.clip(pred[len(y) :], 0, 1)
        models["history_offset/" + name] = np.clip(
            pred[len(y) :] + np.median(y - pred[: len(y)]), 0, 1
        )
    for source in archives:
        mask = lab == source
        estimator = IsotonicRegression(out_of_bounds="clip").fit(hx[mask, 0], hy[mask])
        shift = np.median(y - estimator.predict(e))
        models["history_curve/" + source] = np.clip(estimator.predict(q) + shift, 0, 1)
    ww = np.ones(len(lab))
    for study in archives:
        ww[lab == study] = 1.0 / int((lab == study).sum()) / len(archives)
    train_x = np.vstack([hx, tx])
    train_y = np.r_[hy, y]
    w = np.r_[ww, np.ones(len(y)) / len(y)]
    w /= w.mean()
    scale = StandardScaler().fit(train_x, sample_weight=w)
    for n, est in [
        ("ridge", Ridge(10.0)),
        (
            "forest",
            ExtraTreesRegressor(
                n_estimators=140, min_samples_leaf=6, random_state=42, n_jobs=1
            ),
        ),
    ]:
        est.fit(scale.transform(train_x), train_y, sample_weight=w)
        models["history_joint/" + n] = np.clip(est.predict(scale.transform(qx)), 0, 1)
    if weights:
        from repeat_tabicl_regression import tabicl_predict

        pick = np.concatenate(
            [
                sorted(np.flatnonzero(lab == s), key=lambda j: fold(s + "/" + gene[j]))[
                    :384
                ]
                for s in archives
            ]
        )
        x = np.vstack([hx[pick], tx])
        yy = np.r_[hy[pick], y]
        preds = tabicl_predict(x, yy, qx, str(weights), "cpu", 8, query_batch_size=192)
        for k, v in preds.items():
            models["history_joint/tabicl_" + k] = np.clip(v, 0, 1)
    names = sorted(models)
    values = np.column_stack([models[k] for k in names])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite historical model")
    np.savez_compressed(
        p / f"{tag}_historical.npz",
        ids=ids,
        names=np.array(names),
        values=values,
        archive_sites=lab,
        archive_genes=gene,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    reference = build_reference(a.root)
    for roster in ("primary", "expanded"):
        for s in ("madrid", "bcell", "monocyte"):
            execute(a.root, s, roster, reference, a.weights)
            print(s, roster, "historical issued", flush=True)
