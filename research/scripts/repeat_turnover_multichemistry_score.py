"""Freeze three protein retention banks and score physical gene-median endpoints."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import digest, immutable
from repeat_turnover_graph_score import connected
from repeat_turnover_multichemistry import SITES, normalize_source
from repeat_turnover_multichemistry_fit import TASKS, mix_weights

NOMINEE = "virtual_cell/calibrated_retention"
COMPONENTS = (
    "classical/native/kinetic/calibrated_beta",
    "kumo_large/full/direct/median",
    "tabicl/full/residual/median",
)
ALPHA = 0.05 / (27 * 28)


def physical_target(obs, indices):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(obs[:, indices], axis=1)


def donor_draws(conditions, draws, rng):
    # The clinical donor strata maintain their observed group sizes in every resample.
    all_indices = []
    for group in np.unique(conditions):
        indices = np.flatnonzero(conditions == group)
        all_indices.append(rng.choice(indices, (draws, len(indices)), replace=True))
    return np.column_stack(all_indices)


def bank_paths(root, site):
    base = root / "models"
    return [
        root / (site + "_" + stage + ext)
        for stage in ("blind", "local")
        for ext in (".json", ".npz")
    ] + [
        base / (site + "_features.npz"),
        base / (site + "_native_review.json"),
        *[base / (site + "_" + task + ".npz") for task in TASKS],
    ]


def collect(root, site):
    directory = root / "models"
    with np.load(root / (site + "_local.npz")) as z:
        native = normalize_source(z)
    ids = native["gene"]
    mask = native["anchor"]
    y = native["late"]
    tr = mask & np.isfinite(y)
    held = ids[~mask]
    bank = {}
    cross = {}
    for task in TASKS:
        with np.load(directory / (site + "_" + task + ".npz")) as z:
            p = z["values"]
            names = z["names"].tolist()
            if (
                not np.array_equal(held, z["ids"])
                or not np.array_equal(ids[tr], z["train_ids"])
                or len(set(names)) != len(names)
                or p.shape != (len(held), len(names))
                or not np.isfinite(p).all()
            ):
                raise ValueError(f"Incomplete receiving forecast {site}/{task}")
            bank.update({task + "/" + n: v for n, v in zip(names, p.T, strict=True)})
            if task in ("classical", "kumo_large", "tabicl"):
                cross[task] = z["oof"]
    with np.load(directory / (site + "_donor_controls.npz")) as controls:
        cn = controls["names"].tolist()
        cv = controls["values"]
        if (
            not np.array_equal(controls["ids"], held)
            or len(set(cn)) != len(cn)
            or not cn
            or cv.shape != (len(held), len(cn))
            or not np.isfinite(cv).all()
            or cv.min() < 0
            or cv.max() > 1
        ):
            raise ValueError("Incomplete independent donor calibration controls")
        bank.update({"donor_controls/" + n: v for n, v in zip(cn, cv.T, strict=True)})
    oof = np.column_stack([cross[k] for k in ("classical", "kumo_large", "tabicl")])
    weights = mix_weights(y[tr], oof)
    component = np.column_stack([bank[n] for n in COMPONENTS])
    bank[NOMINEE] = component @ weights
    bank["mix/equal"] = component.mean(1)
    bank["mix/public_pair"] = component[:, 1:].mean(1)
    bank["mix/selected_component"] = component[
        :, np.argmin(abs(oof - y[tr, None]).mean(0))
    ]
    for tag in ("no_history", "no_evidence"):
        bank["mix/" + tag] = (
            np.column_stack(
                [bank[n.replace("/full/", "/" + tag + "/")] for n in COMPONENTS]
            )
            @ weights
        )
    names = sorted(bank)
    payload = {
        "ids": held,
        "names": np.array(names),
        "values": np.column_stack([bank[n] for n in names]),
        "physical": native["physical"],
    }
    path = directory / (site + "_issued.npz")
    if path.exists():
        with np.load(path) as old:
            if any(not np.array_equal(old[k], v) for k, v in payload.items()):
                raise ValueError("Existing native forecasts differ")
    else:
        np.savez_compressed(path, **payload)
    return {
        "genes": len(held),
        "methods": len(names),
        "measured_calibration_genes": int(tr.sum()),
        "weights": weights.tolist(),
        "component_calibration_mae": np.mean(abs(oof - y[tr, None]), axis=0).tolist(),
    }


def required(root):
    paths = [
        root / "frozen_model_plan.md",
        root / "frozen_source_plan.md",
        root / "model_provenance.json",
        root / "complexes.json",
        root / "donor_controls_plan.md",
    ]
    for s in SITES:
        paths.extend(bank_paths(root, s))
        paths.append(root / "models" / (s + "_issued.npz"))
        paths.append(root / "models" / (s + "_donor_controls.npz"))
    return paths


def seal(root):
    roles = {}
    sites = {}
    for s in SITES:
        with np.load(root / (s + "_local.npz")) as z:
            for gene, role in zip(z["ids"].tolist(), z["anchor"].tolist(), strict=True):
                if roles.setdefault(gene, role) != role:
                    raise ValueError("Gene crosses held and calibration populations")
        sites[s] = collect(root, s)
    deps = {str(p.relative_to(root)): digest(p) for p in required(root)}
    meta = json.loads((root / "model_provenance.json").read_text())
    for name, h in meta["local_files"].items():
        if digest(root / name) != h:
            raise ValueError("Changed issuing implementation")
        deps[name] = h
    for name, h in meta["input_files_relative_to_analyses"].items():
        if digest(root.parent / name) != h:
            raise ValueError("Public or historical model dependency changed")
    immutable(
        root / "release.json",
        {"nominee": NOMINEE, "sites": sites, "family_alpha": ALPHA, "sha256": deps},
    )
    return verify_release(root)


def verify_release(root):
    rec = json.loads((root / "release.json").read_text())
    if set(rec.get("sites", {})) != set(SITES) or rec.get("nominee") != NOMINEE:
        raise ValueError("Required cross-laboratory release missing")
    if not {str(p.relative_to(root)) for p in required(root)} <= set(rec["sha256"]):
        raise ValueError("Incomplete native forecast dependencies")
    for p, h in rec["sha256"].items():
        if digest(root / p) != h:
            raise ValueError("A sealed forecast dependency changed")
    return rec


def estimate(obs, forecast, conditions, blocks, who, draws, seed):
    # Each resampled donor set defines a fresh measurable gene median. Repeated genes
    # or complexes are then sampled as intact units. Missing samples affect coverage.
    rng = np.random.default_rng(seed)
    donor = donor_draws(conditions, draws, rng)
    start_order = np.sort(donor, axis=1)
    selections, inverse = np.unique(start_order, axis=0, return_inverse=True)
    unique, index = np.unique(blocks, return_inverse=True)
    scores = np.full((draws, forecast.shape[1]), np.nan)
    for code, choice in enumerate(selections):
        target = physical_target(obs, choice)
        ok = np.flatnonzero(np.isfinite(target))
        if not len(ok):
            continue
        loss = abs(forecast[ok] - target[ok, None])
        totals = np.zeros((len(unique), forecast.shape[1]))
        np.add.at(totals, index[ok], loss)
        sizes = np.bincount(index[ok], minlength=len(unique))
        positions = np.flatnonzero(inverse == code)
        for start in range(0, len(positions), 96):
            loc = positions[start : start + 96]
            count = rng.multinomial(
                len(unique), np.full(len(unique), 1 / len(unique)), size=len(loc)
            )
            denom = count @ sizes
            use = denom > 0
            scores[loc[use]] = (count[use] @ totals) / denom[use, None]
    scores = scores[np.isfinite(scores[:, who])]
    paired = scores - scores[:, who, None]
    rivals = np.arange(forecast.shape[1]) != who
    margin = paired[:, rivals].min(1)
    return {
        "draws_used": len(scores),
        "units": len(unique),
        "largest_block": int(np.bincount(index).max()),
        "lower_family": float(np.quantile(margin, ALPHA)),
        "ci95": np.quantile(margin, [0.025, 0.975]).tolist(),
        "probability_strict_positive": float(np.mean(margin > 1e-12)),
        "paired_ci95": np.quantile(paired, [0.025, 0.975], axis=0).T.tolist(),
    }


def assess(obs, pred, genes, conditions, physical, names, annotations, uncertainty):
    who = names.index(NOMINEE)
    y = physical_target(obs, np.arange(obs.shape[1]))
    ok = np.isfinite(y)
    report = {"issued": len(y), "observed": int(ok.sum())}
    if not ok.any():
        return report
    loss = abs(pred[ok] - y[ok, None]).mean(0)
    rivals = np.arange(len(names)) != who
    best = np.flatnonzero(rivals)[np.argmin(loss[rivals])]
    report.update(
        {
            "rank": 1 + int(np.sum(loss < loss[who] - 1e-12)),
            "strongest": names[best],
            "candidate_mae": float(loss[who]),
            "strongest_mae": float(loss[best]),
            "margin": float(loss[best] - loss[who]),
            "method_mae": dict(zip(names, loss.tolist(), strict=True)),
        }
    )
    report["physical_series"] = {}
    for j, key in enumerate(physical):
        measured = np.isfinite(obs[:, j])
        if measured.any():
            ds = abs(pred[measured] - obs[measured, j, None]).mean(0)
            report["physical_series"][str(key)] = {
                "genes": int(measured.sum()),
                "mae": ds.tolist(),
                "candidate_margin": float(ds[rivals].min() - ds[who]),
            }
    repeated = np.sum(np.isfinite(obs), axis=1) >= 2
    if repeated.any():
        scope = obs[repeated]
        report["reference"] = {
            "genes_replicated": int(repeated.sum()),
            "mean_within_gene_range": float(
                np.mean(np.nanmax(scope, 1) - np.nanmin(scope, 1))
            ),
        }
    if uncertainty and ok.sum() >= 4:
        membership = {}
        for key, members in annotations.items():
            for gene in members:
                membership.setdefault(gene, []).append((len(members), key))
        clusters = np.array(
            [min(membership[g])[1] if g in membership else "@" + g for g in genes[ok]]
        )
        report["uncertainty"] = {}
        shapes = {
            "gene": genes[ok],
            "complex": clusters,
            "connected": connected(genes[ok], annotations),
        }
        for draws in (6000, 60000):
            for k, cluster in shapes.items():
                report["uncertainty"][k] = estimate(
                    obs[ok],
                    pred[ok],
                    conditions,
                    cluster,
                    who,
                    draws,
                    270028,
                )
            if min(v["lower_family"] for v in report["uncertainty"].values()) <= 0:
                break
    return report


def score(root):
    rec = verify_release(root)
    annotations = json.loads((root / "complexes.json").read_text())
    out = {
        "nominee": NOMINEE,
        "release_sha256": digest(root / "release.json"),
        "sites": {},
    }
    for s in SITES:
        with (
            np.load(root / (s + "_local.npz")) as e,
            np.load(root / (s + "_truth.npz")) as t,
            np.load(root / "models" / (s + "_issued.npz")) as p,
        ):
            ids = e["ids"]
            query = ~e["anchor"]
            physical = e["physical"]
            conditions = e["condition"]
            if (
                not np.array_equal(ids, t["ids"])
                or not np.array_equal(physical, t["physical"])
                or not np.array_equal(conditions, t["condition"])
                or not np.array_equal(ids[query], p["ids"])
                or np.isfinite(t["late"][~query]).any()
            ):
                raise ValueError("Native gene roles or physical donor identity differs")
            obs = t["late"][query]
            pred = p["values"]
            names = p["names"].tolist()
            masks = {"all": np.ones(query.sum(), bool)}
            for key in ("prior_turnover", "prior_colorado", "novel_to_prior_assays"):
                if key in e:
                    masks[key] = e[key][query].astype(bool)
                    masks["complement/" + key] = ~masks[key]
            a = {
                k: assess(
                    obs[m],
                    pred[m],
                    ids[query][m],
                    conditions,
                    physical,
                    names,
                    annotations,
                    k == "all",
                )
                for k, m in masks.items()
            }
            for group in np.unique(conditions):
                donor = conditions == group
                if not donor.all():
                    a["condition/" + str(group)] = assess(
                        obs[:, donor],
                        pred,
                        ids[query],
                        conditions[donor],
                        physical[donor],
                        names,
                        annotations,
                        False,
                    )
            out["sites"][s] = {
                "selection": rec["sites"][s],
                "method_order": names,
                "assays": a,
                "truth_sha256": digest(root / (s + "_truth.npz")),
            }
    immutable(root / "scores.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("seal", "verify", "score"))
    a = p.parse_args()
    {"seal": seal, "verify": verify_release, "score": score}[a.stage](a.root)
