"""Reconcile released gene and accession forecast banks on identical measured proteins."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_peptide_turnover_transfer_score import loss_uncertainty
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import connected, physical_target
from repeat_turnover_sparse_source import save_json


def align_bank(ids, values, genes, accession_map=None):
    ids, values, genes = np.asarray(ids), np.asarray(values), np.asarray(genes)
    if (
        len(set(ids)) != len(ids)
        or len(set(genes)) != len(genes)
        or values.ndim != 2
        or len(values) != len(ids)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid source identities or forecast values")
    keys = [accession_map[k] for k in ids] if accession_map is not None else ids
    if set(keys) != set(genes):
        raise ValueError("Archive and receiving roster cover different genes")
    # Dalian and Munich deposited multiple accession rows for some canonical genes.
    rows = {}
    for i, g in enumerate(keys):
        rows.setdefault(g, []).append(i)
    if len(genes) == len(ids):
        return values[[rows[g][0] for g in genes]]
    return np.stack([np.median(values[rows[g]], axis=0) for g in genes])


def archives(root, site):
    prefix = "2026-12-07-repeat-turnover"
    first, external, timed, original, prospect = [
        root / (prefix + s)
        for s in ("", "-external", "-6to7h", "-multichemistry", "-prospects")
    ]
    peptide = root / "2026-12-07-repeat-peptide-turnover-transfer/crucial_signed_result"
    yield "rank_history", prospect / "joint_atlas_development" / (site + ".npz"), None
    yield "median_history", prospect / "reliability_development" / (site + ".npz"), None
    if site in {"padova", "colorado", "colorado_diff"}:
        yield "F27", original / "models" / (site + "_issued.npz"), None
        yield "F33", peptide / "models" / (site + "_issued.npz"), None
        yield "F33_time", peptide / "historical_time_controls" / (site + ".npz"), None
        return
    yield "F16", timed / "forecasts" / (site + ".npz"), None
    if site in {"swiss", "dundee", "bcell", "monocyte"}:
        tasks = ["numeric", "tabicl", "tabdpt"]
        if site in {"bcell", "monocyte"}:
            tasks.extend(["boosted", "kumo_small", "kumo_medium", "kumo_large"])
        for task in tasks:
            yield (
                "F18/" + task,
                timed / "censoring" / (site + "_" + task + ".npz"),
                None,
            )
    if site in {"swiss", "dundee"}:
        yield "F14", external / "forecasts" / (site + ".npz"), None
    if site in {"dalian", "munich"}:
        with np.load(first / (site + "_local.npz")) as source:
            held = ~source["anchor"]
            accession_map = {
                a: g.strip().upper() if g.strip() else "@" + a
                for a, g in zip(source["ids"][held], source["gene"][held], strict=True)
            }
        for area in ("controls", "project"):
            yield "F14/" + area, external / area / (site + ".npz"), accession_map
            for budget in ("primary", "secondary"):
                path = first / area / (site + "_" + budget + ".npz")
                yield "F10/" + area + "/" + budget, path, accession_map


def review(root, output, draws=6000):
    prospect = root / "2026-12-07-repeat-turnover-prospects/joint_atlas_development"
    result = {}
    for current in sorted(prospect.glob("*.npz")):
        site = current.stem
        with np.load(current) as new:
            genes, y = new["ids"], new["observed"]
        names, matrices, roster = [], [], {}
        for label, path, mapping in archives(root, site):
            with np.load(path) as bank:
                ids = bank["ids"]
                if mapping is not None and set(ids) != set(mapping):
                    raise ValueError("Accession bank omitted receiving held accessions")
                matrices.append(align_bank(ids, bank["values"], genes, mapping))
                names.extend(label + "/" + n for n in bank["names"])
                roster[label] = {
                    "sha256": digest(path),
                    "source_rows": len(ids),
                    "methods": len(bank["names"]),
                }
        if len(set(names)) != len(names):
            raise ValueError("Duplicate method identity")
        pred = np.column_stack(matrices)
        if site in {"swiss", "dundee", "bcell", "monocyte"}:
            # The original scorer combines these three already issued columns at fixed weights.
            members = [
                "F18/tabicl/censoring/tabicl/direct/median",
                "F18/tabdpt/censoring/tabdpt/direct/median",
                "F18/tabicl/censoring/tabicl/residual/median",
            ]
            direct, second, residual = (pred[:, names.index(n)] for n in members)
            pred = np.c_[pred, (direct + second) / 2, (direct + second + residual) / 3]
            names.extend(["F18/censoring/public_average", "F18/censoring/fixed_three"])
        ok = np.isfinite(y)
        losses = abs(pred[ok] - y[ok, None]).mean(0)
        score = dict(zip(names, losses.tolist(), strict=True))
        who = names.index("rank_history/ridge/rank")
        result[site] = {
            "enrolled": len(genes),
            "measured": int(ok.sum()),
            "methods": len(names),
            "sources": roster,
            "mae": score,
            "best": min(score, key=score.get),
            "rank_ridge": int(1 + (losses < losses[who] - 1e-12).sum()),
            "rank_gaussian": int(
                1
                + (losses < score["rank_history/gaussian/physical_noise"] - 1e-12).sum()
            ),
        }
        if site == "swiss":
            result[site]["physical_uncertainty"] = swiss_uncertainty(
                root, genes, pred, who, names, y, draws
            )
        print(
            site, len(names), min(score, key=score.get), min(score.values()), flush=True
        )
    save_json(output, result)
    return result


def swiss_uncertainty(root, genes, pred, who, names, y, draws):
    ext = root / "2026-12-07-repeat-turnover-external"
    with (
        np.load(ext / "swiss_truth.npz") as truth,
        np.load(ext / "swiss_local.npz") as local,
    ):
        physical = truth["physical"]
        cols = np.flatnonzero(physical != "")
        if set(local["ids"][~local["anchor"]]) != set(genes) or np.any(
            np.isfinite(truth["late"][:, physical == ""])
        ):
            raise ValueError("Mismatch in recorded Swiss physical provenance")
        order = {g: i for i, g in enumerate(truth["ids"])}
        obs = truth["late"][[order[g] for g in genes]][:, cols]
    if not np.allclose(
        physical_target(obs, np.arange(len(cols))), y, rtol=0, atol=0, equal_nan=True
    ):
        raise ValueError(
            "Recovered physical data disagree with archived development response"
        )
    ok = np.isfinite(y)
    complexes = json.loads(
        (root / "2026-12-07-repeat-turnover-multichemistry/complexes.json").read_text()
    )
    output = {"physical": physical[cols].tolist()}
    for j in range(len(cols)):
        selected = np.array([i for i in range(len(cols)) if i != j])
        target = physical_target(obs, selected)
        use = np.isfinite(target)
        err = abs(pred[use] - target[use, None]).mean(0)
        best = int(err.argmin())
        output.setdefault("omitting_donor", {})[str(physical[cols[j]])] = {
            "measured": int(use.sum()),
            "ridge_rank_mae": float(err[who]),
            "best": names[best],
            "best_mae": float(err[best]),
        }
    for key, blocks in {
        "gene": genes[ok],
        "connected_complex": connected(genes[ok], complexes),
    }.items():
        ci = loss_uncertainty(
            obs[ok],
            pred[ok],
            ["resting"] * len(cols),
            blocks,
            who,
            draws,
            43741,
            alpha=0.025,
        )
        ci["paired_ci95"] = dict(zip(names, ci["paired_ci95"], strict=True))
        output[key] = ci
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("analyses", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    review(args.analyses, args.output)
