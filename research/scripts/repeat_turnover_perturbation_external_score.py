"""Bind the previous paired benchmark and verify both external laboratories before measuring held peptides."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry import ARCHIVE
from repeat_turnover_perturbation_projection import ARMS
from repeat_turnover_perturbation_score import (
    assess,
    contrast,
    difference,
    original_arm,
    paired_bank,
    truth_arm,
    verify_files,
)
from repeat_turnover_sparse_source import save_json, save_npz
from repeat_turnover_transfer37_score import lower, peptides

F45 = "2026-12-07-repeat-turnover-perturbation"
ALPHA = 0.05 / (48 * 49)


def source_roster():
    archive = {k: v for k, v in ARCHIVE.items() if k not in ARMS}
    archive.update(
        colorado=("2026-12-07-repeat-turnover-multichemistry", 6),
        padova=("2026-12-07-repeat-turnover-multichemistry", 7.5),
    )
    if len(archive) != 7 or set(archive) & set(ARMS):
        raise ValueError("Receiving institution leaked into reference")
    return archive


def select(loss):
    if set(loss) != {"cambridge", "nagoya"}:
        raise ValueError("Two complete development laboratories required")
    methods = set(loss["cambridge"])
    if methods != set(loss["nagoya"]) or "classical/null/median" not in methods:
        raise ValueError("Development fields differ")
    scale = {k: r["classical/null/median"] for k, r in loss.items()}
    if not all(np.isfinite(v) and v > 0 for v in scale.values()):
        raise ValueError("Invalid reference error")
    objective = {
        m: float(np.mean([loss[k][m] / scale[k] for k in sorted(loss)]))
        for m in sorted(methods)
    }
    if not all(np.isfinite(v) for v in objective.values()):
        raise ValueError("Nonfinite development score")
    return min(objective, key=lambda m: (objective[m], m)), objective


def nominate(root):
    prior = root.parent / F45
    score = prior / "scores.json"
    old = json.loads(score.read_text())
    if not all(
        (old["family"] == 45, old["release_sha256"] == digest(prior / "release.json"))
    ):
        raise ValueError("Original signed experiment differs")
    loss = {
        s: {m: v["mae"] for m, v in r["all_scores"].items()}
        for s, r in old["sites"].items()
    }
    winner, all_scores = select(loss)
    save_json(
        root / "nomination.json",
        {
            "nominee": winner,
            "equal_site_normalized_mae": all_scores,
            "selected_on_sha256": digest(score),
            "prior_release": digest(prior / "release.json"),
        },
    )
    return winner, sorted(all_scores)


def required(root):
    items = {
        root / n
        for n in (
            "registered_plan.md",
            "history_registry.json",
            "complexes.json",
            "nomination.json",
            "donor_controls_plan.md",
        )
    }
    items.update((root / "repro").glob("*.py"))
    for site, arms in ARMS.items():
        items.update(
            [
                root / "metadata" / (site + "_peptide_archive.json"),
                root / "source" / (site + "_peptides_source.json"),
                root / "source" / (site + "_backbones.npz"),
                root / "source" / (site + "_backbones.json"),
                root / (site + "_features.npz"),
                root / (site + "_source.json"),
                root / "checks" / (site + "_classical_origin.json"),
            ]
        )
        for a in arms:
            items.update(
                root / (a + after)
                for after in (
                    "_blind.npz",
                    "_blind.json",
                    "_local.npz",
                    "_local.json",
                    "_6h_peptides.npz",
                )
            )
    items.add(root / "metadata/swiss_donor_metadata.json")
    for folder in (root / "models", root / "peptide/models"):
        items.update(folder.glob("*.npz"))
        items.update(folder.glob("*.json"))
    return {str(p.relative_to(root)) for p in items}


def receipt_registry(root):
    paths = {}
    for s, (folder, _) in source_roster().items():
        for suffix in ("_local.npz", "_truth.npz"):
            rel = str(Path(folder) / (s + suffix))
            paths[rel] = digest(root.parent / rel)
    return {
        "sources": {k: list(v) for k, v in source_roster().items()},
        "source_sha256": paths,
    }


def verify_release(root):
    if not (root / "release.json").is_file():
        raise ValueError("No complete F48 release")
    rec = json.loads((root / "release.json").read_text())
    if (
        rec["family"] != 48
        or rec["alpha"] != ALPHA
        or set(rec["sites"]) != set(ARMS)
        or set(rec["files"]) != required(root)
    ):
        raise ValueError("Incomplete external roster or source integrity")
    verify_files(root, rec["files"])
    prior = root.parent / F45
    nom = json.loads((root / "nomination.json").read_text())
    if (
        rec["nominee"] != nom["nominee"]
        or digest(prior / "scores.json") != nom["selected_on_sha256"]
    ):
        raise ValueError("F45 nomination differs")
    enrolled = json.loads((root / "history_registry.json").read_text())
    if enrolled["sources"] != {k: list(v) for k, v in source_roster().items()}:
        raise ValueError("Prior sources changed")
    verify_files(root.parent, enrolled["source_sha256"])
    return rec


def seal(root):
    if (root / "release.json").is_file():
        return verify_release(root)
    if any((root / (a + "_truth.npz")).exists() for aa in ARMS.values() for a in aa):
        raise ValueError("External outcome already materialized")
    selected, eligible = nominate(root)
    counts = {}
    for site, arms in ARMS.items():
        for a in arms:
            ids, anchors, n = lower(root, a)
            if n != 266 or peptides(root, a, ids, anchors) != 91:
                raise ValueError("Incomplete original per-arm field")
        meta, _ = paired_bank(root, site, root)
        with np.load(root / "models" / (site + "_paired.npz")) as b:
            names, values = difference(
                original_arm(root, arms[0]), original_arm(root, arms[1]), b["ids"]
            )
            combined = np.r_[b["names"], np.array(["original/" + m for m in names])]
            if sorted(combined) != eligible or selected not in combined:
                raise ValueError(
                    "A previous method failed to transfer or a competitor disappeared"
                )
            save_npz(
                root / "models" / (site + "_issued.npz"),
                {
                    "ids": b["ids"],
                    "anchors": b["anchors"],
                    "names": combined,
                    "values": np.c_[b["values"], values],
                },
            )
            meta.update({"complete_methods": len(combined)})
        counts[site] = meta
    files = required(root)
    if len(files) < 140 or not all((root / f).is_file() for f in files):
        raise ValueError("Missing external source or method")
    rec = {
        "family": 48,
        "alpha": ALPHA,
        "utc": datetime.now(UTC).isoformat(),
        "nominee": selected,
        "sites": counts,
        "files": {f: digest(root / f) for f in sorted(files)},
    }
    save_json(root / "release.json", rec)
    return rec


def score(root):
    rec = verify_release(root)
    ann = json.loads((root / "complexes.json").read_text())
    result = {}
    for site, arms in ARMS.items():
        with np.load(root / "models" / (site + "_issued.npz")) as b:
            ids, pred, names = b["ids"], b["values"], b["names"].tolist()
        c, p = [truth_arm(root, s, ids) for s in arms]
        res = assess(
            ids,
            pred,
            names,
            c,
            p,
            ann,
            rec["nominee"],
            matched=site == "swiss",
            alpha=ALPHA,
        )
        if site == "swiss":
            with np.load(root / (arms[0] + "_local.npz")) as x:
                take = np.where(x["physical"] != "DoXY")[0]
            target = contrast(c, p, take, take)
            ok = np.isfinite(target)
            loss = abs(pred[ok] - target[ok, None]).mean(0)
            res["exclude_DoXY"] = {
                "measured": int(ok.sum()),
                "all_mae": dict(zip(names, loss.tolist(), strict=True)),
            }
        result[site] = res
    save_json(
        root / "scores.json",
        {
            "family": 48,
            "nominee": rec["nominee"],
            "sites": result,
            "release_sha256": digest(root / "release.json"),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=("nominate", "seal", "score"))
    a = cli.parse_args()
    {"nominate": nominate, "seal": seal, "score": score}[a.stage](a.root)
