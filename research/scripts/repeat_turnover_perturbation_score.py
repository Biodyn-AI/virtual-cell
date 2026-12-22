"""Seal treatment-effect predictions before either absolute 24-hour endpoint opens."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from repeat_peptide_turnover_mixed_review import combined
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import connected, physical_target
from repeat_turnover_perturbation import NOMINEE, ORIGINAL, PUBLIC, SITES, TASKS
from repeat_turnover_sparse_source import save_json, save_npz
from repeat_turnover_transfer37_score import verify_release as absolute_release
from scipy.stats import spearmanr

ALPHA = 0.05 / (45 * 46)
PRIMARY = "classical/" + NOMINEE


def indices(source, needed):
    lookup = {g: i for i, g in enumerate(source)}
    if (
        len(lookup) != len(source)
        or len(set(needed)) != len(needed)
        or set(needed) - lookup.keys()
    ):
        raise ValueError("Missing or repeated method or gene identity")
    return [lookup[k] for k in needed]


def difference(control, perturbed, genes):
    names = control["names"].tolist()
    if set(perturbed["names"]) != set(names):
        raise ValueError("Control and perturbed cohorts have different methods")
    a = control["values"][indices(control["ids"], genes)]
    b = perturbed["values"][indices(perturbed["ids"], genes)][
        :, indices(perturbed["names"], names)
    ]
    return names, b - a


def verify_files(root, paths):
    for path, sha in paths.items():
        if digest(root / path) != sha:
            raise ValueError("Changed paired dependency: " + path)


def paired_bank(root, site, original):
    files = []
    f = root / (site + "_features.npz")
    files.extend(
        [
            f,
            root / (site + "_source.json"),
            root / "models" / (site + "_kinetics.json"),
        ]
    )
    with np.load(f) as z:
        anchor = z["role"]
        ids = z["ids"][~anchor]
        tr = z["ids"][anchor & np.isfinite(z["late"]).all(1)]
        if np.isfinite(z["late"][~anchor]).any():
            raise ValueError("Held 24-hour measurement in paired design")
    settings = json.loads((root / (site + "_source.json")).read_text())
    verify_files(original, settings["source"])
    methods = {}
    for task in TASKS:
        path = root / "models" / (site + "_" + task + ".npz")
        files.append(path)
        with np.load(path) as b:
            n = b["names"].tolist()
            v = b["values"]
            if (
                not np.array_equal(b["ids"], ids)
                or not np.array_equal(b["anchors"], tr)
                or len(n) != len(set(n))
                or v.shape != (len(ids), len(n))
                or not np.isfinite(v).all()
                or np.max(abs(v)) > 1
            ):
                raise ValueError("Incomplete paired forecast: " + str(path))
            if task in PUBLIC and not {"direct/median", "residual/median"}.issubset(n):
                raise ValueError("Missing public method")
            methods.update(
                {task + "/" + k: column for k, column in zip(n, v.T, strict=True)}
            )
    if PRIMARY not in methods:
        raise ValueError("No frozen kinetic nomination")
    med = np.stack([methods[m + "/direct/median"] for m in PUBLIC])
    methods["stack/direct_public_mean"] = np.mean(med, axis=0)
    methods["stack/direct_public_median"] = np.median(med, axis=0)
    methods["stack/public_and_ridge"] = (
        methods["stack/direct_public_mean"] + methods["classical/direct/ridge_32"]
    ) / 2
    n = sorted(methods)
    issue = root / "models" / (site + "_paired.npz")
    files.append(issue)
    save_npz(
        issue,
        {
            "ids": ids,
            "anchors": tr,
            "names": np.array(n),
            "values": np.column_stack([methods[k] for k in n]),
        },
    )
    return {"held": len(ids), "anchors": len(tr), "methods": len(n)}, files


def preseal(root):
    name = root / "preseal.json"
    if name.exists():
        receipt = json.loads(name.read_text())
        verify_files(root, receipt["files"])
        return receipt
    original = root.parent / ORIGINAL
    if (original / "release.json").exists() or any(
        (original / (s + "_truth.npz")).exists() for s in (*SITES, *SITES.values())
    ):
        raise ValueError("Absolute endpoints released before paired estimates froze")
    files = [root / "registered_plan.md", *(root / "repro").glob("*.py")]
    for f in (
        "repeat_turnover_perturbation.py",
        "repeat_turnover_perturbation_score.py",
        "repeat_turnover_perturbation_run.py",
    ):
        if root / "repro" / f not in files:
            raise ValueError("Missing paired source " + f)
    summary = {}
    for site in SITES:
        summary[site], dependencies = paired_bank(root, site, original)
        files.extend(dependencies)
    if (original / "release.json").exists():
        raise ValueError("Original release arrived during paired seal")
    receipt = {
        "family": 45,
        "nominee": PRIMARY,
        "alpha": ALPHA,
        "utc": datetime.now(UTC).isoformat(),
        "parent_release_absent": True,
        "parent_rule": "perturbed[gene, method] minus reference[gene, method] for every registered F37 gene, peptide and historical-time method",
        "sites": summary,
        "files": {str(p.relative_to(root)): digest(p) for p in files},
    }
    save_json(name, receipt)
    return receipt


def original_arm(original, site):
    paths = [
        original / "peptide/models" / (site + "_issued.npz"),
        original / "peptide/models" / (site + "_time_controls.npz"),
        original / "models" / (site + "_issued.npz"),
    ]
    with np.load(paths[0]) as p, np.load(paths[1]) as t, np.load(paths[2]) as g:
        names, values = combined(p, t, g)
        if len(names) != 357:
            raise ValueError("Unexpected original field")
        return {"ids": p["ids"], "names": np.array(names), "values": values}


def bind(root):
    original = root.parent / ORIGINAL
    sealed = preseal(root)
    absolute_release(original)
    if (
        sealed["family"] != 45
        or sealed["nominee"] != PRIMARY
        or not sealed["parent_release_absent"]
    ):
        raise ValueError("Invalid paired nomination or chronology")
    files = {}
    for site, other in SITES.items():
        with np.load(root / "models" / (site + "_paired.npz")) as b:
            names, values = difference(
                original_arm(original, site), original_arm(original, other), b["ids"]
            )
            path = root / "models" / (site + "_issued.npz")
            save_npz(
                path,
                {
                    "ids": b["ids"],
                    "anchors": b["anchors"],
                    "names": np.r_[
                        b["names"], np.array(["original/" + m for m in names])
                    ],
                    "values": np.column_stack([b["values"], values]),
                },
            )
        files[str(path.relative_to(root))] = digest(path)
    save_json(
        root / "release.json",
        {
            "family": 45,
            "paired_preseal": digest(root / "preseal.json"),
            "absolute_release": digest(original / "release.json"),
            "files": files,
        },
    )


def contrast(control, perturbed, a, b):
    return physical_target(perturbed, b) - physical_target(control, a)


def intervals(
    control,
    perturbed,
    pred,
    blocks,
    who,
    draws,
    matched,
    *,
    alpha=ALPHA,
    audit_tail=False,
):
    rng = np.random.default_rng(4519)
    left = rng.integers(control.shape[1], size=(draws, control.shape[1]))
    right = (
        left
        if matched
        else rng.integers(perturbed.shape[1], size=(draws, perturbed.shape[1]))
    )
    if matched and control.shape[1] != perturbed.shape[1]:
        raise ValueError("Cannot match unequal physical series")
    plans, index = np.unique(
        np.c_[np.sort(left, axis=1), np.sort(right, axis=1)],
        axis=0,
        return_inverse=True,
    )
    units, groups = np.unique(blocks, return_inverse=True)
    scores = np.full((draws, pred.shape[1]), np.nan)
    for k, plan in enumerate(plans):
        y = contrast(
            control, perturbed, plan[: control.shape[1]], plan[control.shape[1] :]
        )
        ok = np.flatnonzero(np.isfinite(y))
        if not len(ok):
            continue
        loss = abs(pred[ok] - y[ok, None])
        sums = np.zeros((len(units), pred.shape[1]))
        np.add.at(sums, groups[ok], loss)
        count = np.bincount(groups[ok], minlength=len(units))
        slots = np.flatnonzero(index == k)
        for start in range(0, len(slots), 64):
            batch = slots[start : start + 64]
            weights = rng.multinomial(
                len(units), np.full(len(units), 1 / len(units)), size=len(batch)
            )
            n = weights @ count
            use = n > 0
            scores[batch[use]] = (weights[use] @ sums) / n[use, None]
    scores = scores[np.isfinite(scores[:, who])]
    diff = scores - scores[:, who, None]
    margin = diff[:, np.arange(pred.shape[1]) != who].min(1)
    result = {
        "draws": len(scores),
        "units": len(units),
        "lower_family": float(np.quantile(margin, alpha)),
        "reselected_ci95": np.quantile(margin, [0.025, 0.975]).tolist(),
        "paired_ci95": np.quantile(diff, [0.025, 0.975], axis=0).T.tolist(),
    }
    if audit_tail:
        result["nonpositive_margin_draws"] = int((margin <= 0).sum())
    return result


def truth_arm(original, site, ids):
    with (
        np.load(original / (site + "_truth.npz")) as truth,
        np.load(original / (site + "_local.npz")) as local,
    ):
        cols = indices(truth["physical"], local["physical"])
        if (
            set(ids) - set(local["ids"][~local["anchor"]])
            or np.isfinite(
                truth["late"][indices(truth["ids"], local["ids"][local["anchor"]])]
            ).any()
        ):
            raise ValueError("Invalid held physical roles")
        return truth["late"][indices(truth["ids"], ids)][:, cols]


def assess(ids, pred, names, c, p, ann, nominee, *, matched=False, alpha=ALPHA):
    y = contrast(c, p, np.arange(c.shape[1]), np.arange(p.shape[1]))
    ok = np.isfinite(y)
    c, p, genes, pred, y = c[ok], p[ok], ids[ok], pred[ok], y[ok]
    loss = abs(pred - y[:, None]).mean(0)
    who = names.index(nominee)
    rivals = np.flatnonzero(np.arange(len(names)) != who)
    best = rivals[loss[rivals].argmin()]
    measures = {}
    for i, k in enumerate(names):
        v = pred[:, i]
        pos = y > 0
        neg = y < 0
        rank = (
            float(spearmanr(v, y).statistic)
            if np.ptp(v) > 0 and np.ptp(y) > 0
            else None
        )
        measures[k] = {
            "mae": float(loss[i]),
            "bias": float((v - y).mean()),
            "rank_correlation": rank,
            "balanced_sign_accuracy": float(
                ((v[pos] > 0).mean() + (v[neg] <= 0).mean()) / 2
            )
            if pos.any() and neg.any()
            else None,
        }
    uncertainty = {}
    for label, blocks in (
        ("gene", genes),
        ("connected_complex", connected(genes, ann)),
    ):
        for draws in (6000, 60000):
            row = intervals(c, p, pred, blocks, who, draws, matched, alpha=alpha)
            if row["lower_family"] <= 0 or draws == 60000:
                break
        uncertainty[label] = row
    sensitivity = intervals(c, p, pred, genes, who, 6000, not matched, alpha=alpha)
    return {
        "enrolled": len(ids),
        "observed": len(y),
        "positive": int((y > 0).sum()),
        "negative": int((y < 0).sum()),
        "physical_per_arm": [c.shape[1], p.shape[1]],
        "median_effect": float(np.median(y)),
        "mae": float(loss[who]),
        "rank": int(1 + (loss < loss[who] - 1e-12).sum()),
        "strongest": names[best],
        "strongest_mae": float(loss[best]),
        "margin": float(loss[best] - loss[who]),
        "methods": names,
        "all_scores": measures,
        "uncertainty": uncertainty,
        (
            "unpaired_cultures_sensitivity"
            if matched
            else "matched_indices_sensitivity"
        ): sensitivity,
    }


def score(root):
    original = root.parent / ORIGINAL
    if not (root / "release.json").exists():
        bind(root)
    rec = json.loads((root / "release.json").read_text())
    verify_files(root, rec["files"])
    if (
        digest(root / "preseal.json") != rec["paired_preseal"]
        or digest(original / "release.json") != rec["absolute_release"]
    ):
        raise ValueError("Underlying prognostic seal changed")
    preseal(root)
    absolute_release(original)
    ann = json.loads((original / "complexes.json").read_text())
    report = {}
    for site, other in SITES.items():
        with np.load(root / "models" / (site + "_issued.npz")) as bank:
            ids, pred, names = bank["ids"], bank["values"], bank["names"].tolist()
        c, p = [truth_arm(original, s, ids) for s in (site, other)]
        report[site] = assess(ids, pred, names, c, p, ann, PRIMARY)
    save_json(
        root / "scores.json",
        {
            "family": 45,
            "nominee": PRIMARY,
            "alpha": ALPHA,
            "release_sha256": digest(root / "release.json"),
            "sites": report,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=["preseal", "bind", "score"])
    args = cli.parse_args()
    {"preseal": preseal, "bind": bind, "score": score}[args.stage](args.root)
