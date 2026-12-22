"""Seal prospective drug forecasts and compare them on identical receiving assays."""

import argparse
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from repeat_drug_data import (
    digest,
    write_json,
    allowed_values,
    matrix,
    RECIPIENTS,
    RESPONSE,
)


def average_ranks(pred, y):
    # Average within-compound Spearman correlations, counting a constant prediction as zero.
    results = []
    for j in np.flatnonzero(np.isfinite(y).sum(0) >= 8):
        keep = np.isfinite(y[:, j])
        actual = rankdata(y[keep, j])
        actual -= actual.mean()
        ranked = rankdata(pred[:, keep, j], axis=1)
        ranked -= ranked.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(ranked, axis=1) * np.linalg.norm(actual)
        results.append(
            np.divide(
                ranked @ actual, norm, out=np.zeros(len(pred)), where=norm > 1e-10
            )
        )
    return np.mean(results, axis=0)


def seal(folder, reserve=False):
    paths = [
        folder / f"{s}_{k}.npz" for s in RECIPIENTS for k in ("inputs", "forecasts")
    ]
    paths += [
        folder / "frozen_plan.md",
        folder / "cohort.json",
        Path(__file__).with_name("repeat_drug.py"),
    ]
    if reserve:
        paths.append(Path(__file__).with_name("repeat_drug_reserve.py"))
    for assay in RECIPIENTS:
        with np.load(folder / f"{assay}_forecasts.npz") as f:
            if not np.isfinite(f["values"]).all():
                raise ValueError("Nonfinite forecast")
    write_json(folder / "seal.json", {p.name: digest(p) for p in paths})


def interval(delta):
    return [float(x) for x in np.quantile(delta, [0.025, 0.975])]


def review(folder, reserve=False):
    src = folder.parent if reserve else folder
    nominee = "consensus_transfer" if reserve else "calibrated_potency"
    ablation = "top3_generic" if reserve else "generic_top3"
    for name, value in json.loads((folder / "seal.json").read_text()).items():
        path = folder / name
        if name.endswith(".py"):
            frozen = folder / "frozen_code" / name
            path = frozen if frozen.exists() else Path(__file__).with_name(name)
        if digest(path) != value:
            raise ValueError(f"Seal changed for {name}")
    out = {}
    all_families = set()
    with zipfile.ZipFile(src / "source/csa_data.zip") as archive:
        original = pd.read_csv(
            archive.open(RESPONSE),
            sep="\t",
            usecols=["source", "improve_sample_id", "improve_chem_id", "auc"],
        )
    rng = np.random.default_rng(20261206)
    for assay in RECIPIENTS:
        with (
            np.load(folder / f"{assay}_forecasts.npz") as f,
            np.load(folder / f"{assay}_inputs.npz") as inputs,
        ):
            names = f["names"].tolist()
            pred = f["values"].astype(float)
            models = f["models"]
            drugs = f["drugs"]
            families = f["families"]
            eligible = f["eligible"]
            swapped = f["swapped"]
            tissues = f["tissues"]
            pilot = inputs["pilot_indices"]
            historical = set(inputs["families"][inputs["training"]])
            if historical & set(families) or set(families) & all_families:
                raise ValueError("Held family overlap")
            all_families.update(families)
        wanted = set(models)
        chemistry = set(drugs) - set(drugs[pilot])
        raw = allowed_values(
            src,
            lambda s, c, d: (
                ("auc",) if s == assay and c in wanted and d in chemistry else ()
            ),
        )
        actual = matrix(raw, models, drugs, "auc")
        actual[~eligible] = np.nan
        check = original[original.source.eq(assay)].pivot_table(
            index="improve_sample_id",
            columns="improve_chem_id",
            values="auc",
            aggfunc="median",
        )
        second = check.reindex(index=models, columns=drugs).to_numpy()
        second[~eligible] = np.nan
        np.testing.assert_allclose(actual, second, rtol=0, atol=1e-14)
        rows = np.isfinite(actual).any(1)
        actual = actual[rows]
        pred = pred[:, rows]
        swapped = swapped[rows]
        tissues = tissues[rows]
        ids = models[rows]
        all_drugs = np.isfinite(actual).any(0)
        actual = actual[:, all_drugs]
        pred = pred[:, :, all_drugs]
        swapped = swapped[:, all_drugs]
        np.savez_compressed(
            folder / f"{assay}_held.npz",
            actual=actual,
            models=ids,
            drugs=drugs[all_drugs],
            families=families[rows],
        )
        active = names.index(nominee)
        peers = np.delete(np.arange(len(names)), active)
        errors = np.abs(pred - actual)
        donor = np.nanmean(errors, axis=2)
        scores = donor.mean(1)
        best = peers[np.argmin(scores[peers])]
        n = len(actual)
        nd = len(actual.T)
        reps = 5000
        boots = rng.integers(n, size=(reps, n))
        fits = donor[:, boots].mean(axis=-1)
        matched = np.nanmean(abs(swapped - actual), axis=1) - donor[active]
        tissue_loss = np.stack(
            [donor[:, tissues == g].mean(1) for g in np.unique(tissues)], axis=1
        )
        tboot = rng.integers(tissue_loss.shape[1], size=(reps, tissue_loss.shape[1]))
        tfit = tissue_loss[:, tboot].mean(axis=-1)
        pair_gains = []
        for _ in range(20):
            drug_weights = rng.multinomial(nd, np.full(nd, 1 / nd), size=100)
            denom = np.isfinite(actual).astype(float) @ drug_weights.T
            value = np.einsum("mdk,rk->mdr", np.nan_to_num(errors), drug_weights)
            per = np.divide(
                value,
                denom[None],
                out=np.full_like(value, np.nan),
                where=denom[None] > 0,
            )
            donor_weights = rng.multinomial(n, np.full(n, 1 / n), size=100).T
            weights = np.where(denom > 0, donor_weights, 0)
            acc = np.nansum(per * weights[None], axis=1) / weights.sum(0)[None]
            pair_gains.extend(acc[peers].min(0) - acc[active])
        ranks = average_ranks(pred, actual)
        leave = np.array(
            [
                average_ranks(pred[:, np.arange(n) != i], actual[np.arange(n) != i])
                for i in range(n)
            ]
        )
        pseudo = n * ranks - (n - 1) * leave
        pseudo += ranks - pseudo.mean(0)
        rank_boot = pseudo[boots].mean(1).T
        rbest = peers[np.argmax(ranks[peers])]
        out[assay] = dict(
            held_families=n,
            compounds=nd,
            measured=int(np.isfinite(actual).sum()),
            eligible_families_before_target_completeness=len(models),
            methods=len(names),
            mae=dict(zip(names, scores)),
            best=names[best],
            candidate=nominee,
            gain=float(scores[best] - scores[active]),
            fixed_ci=interval(fits[best] - fits[active]),
            reselected_ci=interval(fits[peers].min(0) - fits[active]),
            tissue_n=len(np.unique(tissues)),
            tissue_reselected_ci=interval(tfit[peers].min(0) - tfit[active]),
            donor_chemical_reselected_ci=interval(pair_gains),
            matched_pilot_gain=float(matched.mean()),
            matched_pilot_ci=interval(matched[boots].mean(1)),
            delta_to_generic=float(scores[names.index(ablation)] - scores[active]),
            generic_gain_ci=interval(fits[names.index(ablation)] - fits[active]),
            rank=dict(zip(names, ranks)),
            rank_best=names[rbest],
            rank_gain=float(ranks[active] - ranks[rbest]),
            rank_reselected_ci=interval(rank_boot[active] - rank_boot[peers].max(0)),
            raw_reader_agreement=float(
                np.nanmax(abs(second[rows][:, all_drugs] - actual))
            ),
        )
    write_json(folder / "scores.json", out)
    print(
        {
            k: {
                z: x[z]
                for z in (
                    "held_families",
                    "compounds",
                    "measured",
                    "best",
                    "gain",
                    "reselected_ci",
                    "matched_pilot_gain",
                    "delta_to_generic",
                    "rank_gain",
                )
            }
            for k, x in out.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["seal", "score"])
    p.add_argument("folder", type=Path)
    p.add_argument("--reserve", action="store_true")
    a = p.parse_args()
    (seal if a.stage == "seal" else review)(a.folder, a.reserve)
