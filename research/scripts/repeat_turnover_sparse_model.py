"""Estimate sparse isotope measurement reliability using different peptides of the same protein."""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_timed import (
    features,
    fit_transport,
    physical_controls,
    safe_logit,
    summarize_genes,
)
from scipy.special import expit
from sklearn.linear_model import Ridge

HISTORICAL = ("dalian", "munich", "swiss", "dundee")


def fold(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


def distinct_reference(direct):
    values = np.asarray(direct, float)
    out = np.full(len(values), np.nan)
    finite = np.flatnonzero(np.isfinite(values))
    if len(finite):
        out[~np.isfinite(values)] = np.median(values[finite])
    if len(finite) > 1:
        for i in finite:
            out[i] = np.median(values[finite[finite != i]])
    return out


def measurement_features(table, field):
    level = safe_logit(table[field].to_numpy(float))
    strength = table.log_strength.to_numpy(float)
    return np.column_stack([level, strength, level * strength])


def calibrate_peptides(raw, core_genes):
    raw = raw.copy()
    raw["gene"] = raw.gene.str.strip().str.upper()
    # The envelope ratio is valid only when both channel measurements share a source fraction.
    raw = raw[np.isfinite(raw.direct) | np.isfinite(raw.envelope)].copy()
    total = raw[["old", "new"]].sum(axis=1, min_count=1)
    raw["log_strength"] = np.log10(np.maximum(1.0, total))
    order = ["gene", "physical", "sequence"]
    t = raw.groupby(order, as_index=False)[
        ["direct", "envelope", "log_strength"]
    ].median()
    for _, g in t.groupby("physical"):
        values = g.log_strength
        center = values.median()
        width = max(0.25, float(values.quantile(0.75) - values.quantile(0.25)))
        t.loc[g.index, "log_strength"] = np.clip(
            (values.fillna(center) - center) / width, -5.0, 5.0
        )
    core = t.gene.isin(core_genes)
    t["reference"] = np.nan
    t.loc[core, "reference"] = (
        t[core].groupby(["gene", "physical"]).direct.transform(distinct_reference)
    )
    t["fold"] = [fold(g) % 4 for g in t.gene]
    reports = {}
    for channel in ("direct", "envelope"):
        complete = core & t.reference.notna() & t[channel].notna()
        known = t[channel].notna()
        t[channel + "_corrected"] = np.nan
        for n in [-1, 0, 1, 2, 3]:
            # Out-of-gene estimates for source genes also keep the synthetic sparse examples honest.
            train = complete if n == -1 else complete & t["fold"].ne(n)
            target = known & (~core if n == -1 else core & t["fold"].eq(n))
            if not target.any():
                continue
            if train.sum() < 4:
                t.loc[target, channel + "_corrected"] = t.loc[target, channel]
                continue
            v = t[train]
            repetitions = (
                v.groupby(["gene", "physical"])[channel].transform("size").to_numpy()
            )
            weight = 1 / repetitions
            model = Ridge(3.0).fit(
                measurement_features(v, channel),
                safe_logit(v.reference.to_numpy()),
                sample_weight=weight / weight.mean(),
            )
            t.loc[target, channel + "_corrected"] = expit(
                model.predict(measurement_features(t[target], channel))
            )
        a = t[complete]
        if len(a):
            per = (
                a.assign(
                    raw_error=abs(a[channel] - a.reference),
                    adjusted_error=abs(a[channel + "_corrected"] - a.reference),
                )
                .groupby("gene")[["raw_error", "adjusted_error"]]
                .mean()
            )
            reports[channel] = {
                "peptide_series": len(a),
                "genes": len(per),
                **per.mean().to_dict(),
            }
    return t, reports


def sparse_sample(peptides, stratum, thin):
    if stratum not in ("one_pair", "envelope_only"):
        raise ValueError("Unknown sparse stratum")
    out = np.full((4, 7), np.nan)
    for rep, g in peptides.groupby("physical"):
        d = g[g.direct.notna()]
        e = g[g.envelope.notna()]
        if thin:
            # One physically observed peptide supplies each pseudo-sparse channel.
            # Sorting by identity makes thinning independent of record and fraction order.
            def pick(s, tag):
                if s.empty:
                    return s
                j = min(
                    s.index,
                    key=lambda i: fold(
                        tag + str(s.at[i, "gene"]) + "/" + str(s.at[i, "sequence"])
                    ),
                )
                return s.loc[[j]]

            d = pick(d, "direct") if stratum == "one_pair" else d.iloc[:0]
            e = pick(e, "envelope")
        if not len(d) and not len(e):
            continue
        out[int(rep)] = [
            d.direct.median(),
            e.envelope.median(),
            d.direct_corrected.median(),
            e.envelope_corrected.median(),
            len(d),
            len(e),
            g.log_strength.median(),
        ]
    return out


def assemble(root, timed, site, roster):
    folder = root if roster == "primary" else root / "site_specific"
    with np.load(timed / f"{site}_local.npz") as z:
        core = summarize_genes(z, 6 if site == "madrid" else 7)
    with np.load(root / "source" / f"{site}_early_peptides.npz") as z:
        native = pd.DataFrame({k: z[k] for k in z.files})
    peptides, review = calibrate_peptides(native, set(core["gene"]))
    groups = {g: f for g, f in peptides.groupby("gene", sort=False)}
    with np.load(folder / f"{site}_local.npz") as z:
        ids = z["ids"]
        sparse = np.char.upper(z["gene"])
        strata = z["stratum"]
        role = z["anchor"]
        late = z["late_cal"]
        original = z["early"]
        if (
            np.isfinite(late[~role]).any()
            or len(set(sparse)) != len(sparse)
            or set(core["gene"]) & set(sparse)
        ):
            raise ValueError("Invalid sparse measurement or training role")
    rows = []
    genes = []
    labels = []
    kinds = []
    flags = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, (gene, kind) in enumerate(zip(sparse, strata)):
            p = sparse_sample(groups[gene], kind, False)
            raw = np.where(np.isfinite(p[:, 0]), p[:, 0], p[:, 1])
            if not np.allclose(raw, original[i], equal_nan=True, rtol=0, atol=1e-10):
                raise ValueError(
                    "Sparse early peptide reconstruction differs at " + gene
                )
            rows.append(p)
            genes.append(gene)
            labels.append(np.nanmean(late[i]))
            kinds.append(kind)
            flags.append(bool(role[i]))
        for i, gene in enumerate(core["gene"]):
            if not core["anchor"][i] or not np.isfinite(core["late"][i]):
                continue
            kind = "one_pair" if fold(gene + "mode") % 2 else "envelope_only"
            p = sparse_sample(groups[gene], kind, True)
            if not np.isfinite(p[:, :2]).any():
                continue
            rows.append(p)
            genes.append(gene)
            labels.append(core["late"][i])
            kinds.append(kind)
            flags.append(True)
    rows = np.stack(rows)
    genes = np.asarray(genes, str)
    labels = np.asarray(labels)
    kinds = np.asarray(kinds, str)
    early = np.where(np.isfinite(rows[:, :, 0]), rows[:, :, 0], rows[:, :, 1])
    adjusted = np.where(np.isfinite(rows[:, :, 2]), rows[:, :, 2], rows[:, :, 3])
    if not np.isfinite(early).any(1).all() or not np.isfinite(adjusted).any(1).all():
        raise ValueError("Missing selected early ratio")
    return ids, genes, labels, kinds, np.asarray(flags), rows, early, adjusted, review


def prepare(root, timed, site, roster):
    ids, genes, y, strata, role, rows, early, adjusted, review = assemble(
        root, timed, site, roster
    )
    t = 6 if site == "madrid" else 7
    a = root.parent
    archives = {}
    for i, study in enumerate(HISTORICAL):
        source = a / (
            "2026-12-07-repeat-turnover"
            if i < 2
            else "2026-12-07-repeat-turnover-external"
        )
        with (
            np.load(source / f"{study}_local.npz") as z,
            np.load(source / f"{study}_truth.npz") as held,
        ):
            archives[study] = summarize_genes(z, 6, held)
    fit = role & np.isfinite(y)
    query = ~role
    native = {}
    parts = []
    for name, e in [("raw", early), ("reliable", adjusted)]:
        xi, projection = features(
            {"gene": genes, "early": e[:, np.isfinite(e).any(0)], "time": t}, archives
        )
        parts.append(xi)
        prior = fit_transport(xi, projection, y, fit, query)
        prior.update(physical_controls(xi[:, 0], y, fit, query, t))
        native.update({name + "/" + k: v for k, v in prior.items()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summary = np.c_[
            np.nanmean(rows, axis=1),
            np.nanstd(rows, axis=1),
            strata == "one_pair",
            np.isfinite(early).sum(1),
        ]
    x = np.c_[
        parts[0], parts[1], np.nan_to_num(summary, nan=-2.0), ~np.isfinite(summary)
    ]
    raw_kinetic = np.nanmean(early, axis=1) ** (24 / t)
    kinetic = np.nanmean(adjusted, axis=1) ** (24 / t)
    n = len(ids)
    sparse_fit = fit & (np.arange(len(y)) < n)
    for label, base in [("raw", raw_kinetic), ("reliable", kinetic)]:
        for scope, m in [("all_cal", fit), ("sparse_cal", sparse_fit)]:
            if not m.any():
                continue
            bias = np.median(y[m] - base[m])
            native[f"{label}/{scope}_offset"] = np.clip(base[query] + bias, 0, 1)
    # This geometric calculation is a primary explicit component of the candidate.
    center = kinetic + np.median(y[fit] - kinetic[fit])
    paths = root / "models"
    paths.mkdir(exist_ok=True)
    tag = site + "_" + roster
    np.savez_compressed(
        paths / (tag + "_features.npz"),
        ids=genes[query],
        source_ids=ids[query[:n]],
        train_X=x[fit],
        test_X=x[query],
        train_y=y[fit],
        train_prior=kinetic[fit],
        query_prior=kinetic[query],
        train_raw=raw_kinetic[fit],
        query_raw=raw_kinetic[query],
        sparse_train=sparse_fit[fit],
        stratum=strata[query],
        train_gene=genes[fit],
    )
    names = sorted(native)
    np.savez_compressed(
        paths / (tag + "_native.npz"),
        ids=genes[query],
        names=names,
        values=np.stack([native[k] for k in names], axis=1),
    )
    (paths / (tag + "_review.json")).write_text(
        json.dumps(
            {
                "early_cross_gene": review,
                "sparse_features": n,
                "held": int(query.sum()),
                "sparse_cal_labels": int(sparse_fit.sum()),
                "additional_core_labels": int((fit & ~sparse_fit).sum()),
                "center_finite": int(np.isfinite(center[query]).sum()),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("timed", type=Path)
    p.add_argument("site")
    p.add_argument("roster", choices=["primary", "expanded"])
    a = p.parse_args()
    prepare(a.root, a.timed, a.site, a.roster)
