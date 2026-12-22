"""Seal all peptide-budget forecasts before the original release, then score against native held donors."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_peptide_turnover_transfer_data import SITES, SOURCE
from repeat_peptide_turnover_transfer_fit import NOMINEE, PUBLIC, TASKS, local_rows
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_review import physical_reference
from repeat_turnover_multichemistry_score import (
    connected,
    donor_draws,
    physical_target,
    verify_release,
)
from repeat_turnover_sparse_source import save_npz

PRIMARY = "classical/" + NOMINEE
ALPHA = 0.05 / (33 * 34)


def validate_bank(bank, ids, anchors):
    names = bank["names"]
    values = bank["values"]
    if (
        not np.array_equal(bank["ids"], ids)
        or not np.array_equal(bank["anchors"], anchors)
        or len(names) == 0
        or len(set(names)) != len(names)
        or values.shape != (len(ids), len(names))
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
    ):
        raise ValueError("Peptide budget or forecast bounds differ")


def seal(root):
    original = root.parent / SOURCE
    if (original / "release.json").exists():
        raise ValueError("Original F27 bank was released before the F33 joint seal")
    dependencies = {
        p.name: digest(p)
        for p in (root / "registered_plan.md", root / "registered_constants.json")
    }
    dependencies.update(
        {str(p.relative_to(root)): digest(p) for p in (root / "repro").glob("*.py")}
    )
    sites = {}
    cross = {}
    for site in SITES:
        p = root / "models" / (site + "_peptides.npz")
        with np.load(p) as z:
            tr, qu = local_rows(z)
            ids = z["ids"][qu]
            anchors = z["ids"][tr]
            for gene, role in zip(z["ids"], z["anchor"], strict=True):
                if cross.setdefault(gene, role) != role:
                    raise ValueError("F33 canonical gene role differs across sites")
        registry = p.with_suffix(".json")
        deps = {
            str(p.relative_to(root)): digest(p),
            str(registry.relative_to(root)): digest(registry),
        }
        bits = {}
        for task in TASKS:
            path = root / "models" / (site + "_" + task + ".npz")
            rec = path.with_suffix(".json")
            receipt = json.loads(rec.read_text())
            if (
                not receipt["holdout_closed"]
                or receipt["forecast_sha256"] != digest(path)
                or receipt["panel_sha256"] != digest(p)
            ):
                raise ValueError("Pre-outcome prediction receipt differs")
            with np.load(path) as bank:
                validate_bank(bank, ids, anchors)
                bits.update(
                    {
                        task + "/" + n: v
                        for n, v in zip(bank["names"], bank["values"].T, strict=True)
                    }
                )
            deps.update(
                {
                    str(path.relative_to(root)): digest(path),
                    str(rec.relative_to(root)): digest(rec),
                }
            )
        # Include simple blends of the independent prior model and serious public
        # estimates; all underlying forecasts were trained on the matched inputs.
        median_public = np.column_stack([bits[k + "/direct/median"] for k in PUBLIC])
        bits["blend/public_mean"] = median_public.mean(1)
        bits["blend/public_median"] = np.median(median_public, axis=1)
        bits["blend/public_and_prior"] = (bits["blend/public_mean"] + bits[PRIMARY]) / 2
        names = sorted(bits)
        issued = root / "models" / (site + "_issued.npz")
        save_npz(
            issued,
            {
                "ids": ids,
                "anchors": anchors,
                "names": np.array(names),
                "values": np.column_stack([bits[n] for n in names]),
            },
        )
        deps[str(issued.relative_to(root))] = digest(issued)
        dependencies.update(deps)
        sites[site] = {
            "held": len(ids),
            "calibration": len(anchors),
            "methods": len(names),
        }
    if (original / "release.json").exists():
        raise ValueError("Original outcomes were released during sealing")
    immutable(
        root / "release.json",
        {
            "nominee": PRIMARY,
            "utc": datetime.now(UTC).isoformat(),
            "family": 33,
            "alpha": ALPHA,
            "sites": sites,
            "sha256": dependencies,
            "original_f27_release_absent": True,
        },
    )


def verified(root):
    rec = json.loads((root / "release.json").read_text())
    if (
        set(rec["sites"]) != set(SITES)
        or rec["nominee"] != PRIMARY
        or not rec["original_f27_release_absent"]
    ):
        raise ValueError("Invalid F33 release")
    for path, sha in rec["sha256"].items():
        if digest(root / path) != sha:
            raise ValueError("Frozen F33 dependency changed: " + path)
    return rec


def loss_uncertainty(obs, pred, conditions, blocks, who, draws, seed, *, alpha=ALPHA):
    rng = np.random.default_rng(seed)
    donor = donor_draws(np.asarray(conditions), draws, rng)
    acquisitions, which = np.unique(np.sort(donor, axis=1), axis=0, return_inverse=True)
    units, groups = np.unique(blocks, return_inverse=True)
    scores = np.full((draws, pred.shape[1]), np.nan)
    for code, choice in enumerate(acquisitions):
        target = physical_target(obs, choice)
        ok = np.flatnonzero(np.isfinite(target))
        if not len(ok):
            continue
        loss = abs(pred[ok] - target[ok, None])
        sums = np.zeros((len(units), pred.shape[1]))
        np.add.at(sums, groups[ok], loss)
        sizes = np.bincount(groups[ok], minlength=len(units))
        slots = np.flatnonzero(which == code)
        for start in range(0, len(slots), 96):
            loc = slots[start : start + 96]
            weights = rng.multinomial(
                len(units), np.full(len(units), 1 / len(units)), size=len(loc)
            )
            denom = weights @ sizes
            use = denom > 0
            scores[loc[use]] = (weights[use] @ sums) / denom[use, None]
    scores = scores[np.isfinite(scores[:, who])]
    paired = scores - scores[:, who, None]
    margins = np.min(paired[:, np.arange(pred.shape[1]) != who], axis=1)
    return {
        "draws": len(scores),
        "units": len(units),
        "lower_family": float(np.quantile(margins, alpha)),
        "margin_ci95": np.quantile(margins, [0.025, 0.975]).tolist(),
        "probability_strict_positive": float(np.mean(margins > 1e-12)),
        "paired_ci95": np.quantile(paired, [0.025, 0.975], axis=0).T.tolist(),
    }


def evaluate(
    obs,
    pred,
    names,
    genes,
    conditions,
    physical,
    annotations,
    draws,
    *,
    nominee=PRIMARY,
    alpha=ALPHA,
):
    target = physical_target(obs, np.arange(obs.shape[1]))
    ok = np.isfinite(target)
    root = {"enrolled": len(ok), "observed": int(ok.sum())}
    if not ok.any():
        return root
    who = names.index(nominee)
    e = abs(pred[ok] - target[ok, None]).mean(0)
    rivals = np.flatnonzero(np.arange(len(names)) != who)
    best = int(rivals[np.argmin(e[rivals])])
    root.update(
        nominee_mae=float(e[who]),
        rank=int(1 + np.sum(e < e[who] - 1e-12)),
        strongest=names[best],
        strongest_mae=float(e[best]),
        gain=float(e[best] - e[who]),
        all_mae=dict(zip(names, e.tolist(), strict=True)),
        physical={
            str(s): int(np.isfinite(obs[:, i]).sum()) for i, s in enumerate(physical)
        },
        repeat_reference=physical_reference(pred, obs, conditions, names),
    )
    if not draws:
        return root
    membership = {}
    for k, members in annotations.items():
        for g in members:
            membership.setdefault(g, []).append((len(members), k))
    block = {
        "gene": genes[ok],
        "complex": np.array(
            [min(membership[g])[1] if g in membership else "@" + g for g in genes[ok]]
        ),
        "connected": connected(genes[ok], annotations),
    }
    for samples in (draws, 60000):
        root["uncertainty"] = {
            k: loss_uncertainty(
                obs[ok], pred[ok], conditions, v, who, samples, 330027, alpha=alpha
            )
            for k, v in block.items()
        }
        if (
            min(d["lower_family"] for d in root["uncertainty"].values()) <= 0
            or samples == 60000
        ):
            break
    return root


def score(root):
    release = verified(root)
    original = root.parent / SOURCE
    verify_release(original)
    annotations = json.loads((original / "complexes.json").read_text())
    result = {
        "nominee": PRIMARY,
        "family_alpha": ALPHA,
        "F33_sha256": digest(root / "release.json"),
        "F27_sha256": digest(original / "release.json"),
        "sites": {},
    }
    for site in SITES:
        with (
            np.load(original / (site + "_truth.npz")) as truth,
            np.load(original / (site + "_local.npz")) as local,
            np.load(root / "models" / (site + "_issued.npz")) as bank,
        ):
            q = ~local["anchor"]
            genes = local["ids"][q]
            if (
                not np.array_equal(bank["ids"], genes)
                or not np.array_equal(truth["ids"], local["ids"])
                or not np.array_equal(local["physical"], truth["physical"])
            ):
                raise ValueError("Physical series or gene roster changed")
            names = bank["names"].tolist()
            pred = bank["values"]
            obs = truth["late"][q]
            conditions, physical = local["condition"], local["physical"]
            scopes = {
                "all": np.ones(len(genes), bool),
                "historically_novel": local["novel_to_prior_assays"][q],
            }
            assays = {
                k: evaluate(
                    obs[v],
                    pred[v],
                    names,
                    genes[v],
                    conditions,
                    physical,
                    annotations,
                    6000 if k == "all" else 0,
                )
                for k, v in scopes.items()
                if v.any()
            }
            for condition in np.unique(conditions):
                select = conditions == condition
                if not select.all():
                    assays["condition/" + str(condition)] = evaluate(
                        obs[:, select],
                        pred,
                        names,
                        genes,
                        conditions[select],
                        physical[select],
                        annotations,
                        0,
                    )
            with np.load(original / "models" / (site + "_issued.npz")) as prior:
                if not np.array_equal(prior["ids"], genes):
                    raise ValueError("Original benchmark roster differs")
                y = physical_target(obs, np.arange(obs.shape[1]))
                ok = np.isfinite(y)
                original_mae = (
                    {
                        n: float(v)
                        for n, v in zip(
                            prior["names"],
                            abs(prior["values"][ok] - y[ok, None]).mean(0),
                            strict=True,
                        )
                    }
                    if ok.any()
                    else {}
                )
            result["sites"][site] = {
                "method_order": names,
                "selection": release["sites"][site],
                "scores": assays,
                "earlier_budget_mae": original_mae,
                "truth_sha256": digest(original / (site + "_truth.npz")),
            }
    immutable(root / "scores.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=("seal", "verify", "score"))
    args = cli.parse_args()
    {"seal": seal, "verify": verified, "score": score}[args.stage](args.root)
