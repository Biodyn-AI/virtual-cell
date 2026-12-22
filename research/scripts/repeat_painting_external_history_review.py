"""Rebuild masked-study morphology scores and compare forecasts with separate physical plates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_painting_external_history_data import verify_release


def repeat_reference(raw, values, identities):
    """Allocate equal weight per chemical, then within chemical per target plate."""
    methods, observed, counts, ids = [], [], [], []
    for i, ident in enumerate(identities):
        rows = raw[:, i]
        rows = rows[np.isfinite(rows).all(1)].astype(float)
        if len(rows) < 2:
            continue
        remaining = (rows.sum(0) - rows) / (len(rows) - 1)
        observed.append(float(np.abs(rows - remaining).mean()))
        methods.append(np.abs(rows[:, None] - values[i][None]).mean((0, 2)))
        counts.append(len(rows))
        ids.append(ident)
    if not ids:
        return {"compounds": 0, "physical_comparisons": 0}
    return {
        "compounds": len(ids),
        "physical_comparisons": sum(counts),
        "range_of_plates": [min(counts), max(counts)],
        "other_plate_mae": float(np.mean(observed)),
        "method_mae": np.mean(methods, axis=0).tolist(),
    }


def rebuild(folder, site):
    """Align each forecast by explicit chemical ID independently of the official scorer."""
    history = folder.parent / "historical_transfer/history_verified.npz"
    receipt = json.loads((folder / "release.json").read_text())["sha256"]
    for path, sha in receipt.items():
        with (folder / path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"Sealed object changed: {path}")
    if not any((folder / k).resolve() == history.resolve() for k in receipt):
        raise ValueError("Verified historical measurements missing from seal")
    banks = {}
    common = None
    for path in sorted(receipt):
        if not path.endswith(".npz") or not path.startswith("verified/"):
            continue
        with np.load(folder / path) as model:
            if f"labels{site}" not in model:
                continue
            group = (
                "generic" if "/generic/" in path else Path(path).stem.rsplit("_", 1)[0]
            )
            current = list(model[f"ids{site}"])
            if common is None:
                common = sorted(current)
            if set(current) != set(common) or len(set(current)) != len(current):
                raise ValueError(f"Prediction coverage differs in {path}")
            ix = pd.Index(current).get_indexer(common)
            pred = model[f"values{site}"][ix]
            for j, label in enumerate(model[f"labels{site}"]):
                name = f"{group}/{label}"
                if name in banks or not np.isfinite(pred[:, j]).all():
                    raise ValueError("Repeated method or nonfinite predictions")
                banks[name] = pred[:, j]
    names = sorted(banks)
    values = np.stack([banks[n] for n in names], axis=1)
    with np.load(folder / "truth.npz") as outcomes:
        pos = pd.Index(outcomes["ids"]).get_indexer(common)
        if (pos < 0).any():
            raise ValueError("Issued chemical ID missing from release")
        dims = len(outcomes["features"]) - 8
        raw = outcomes[f"profile{site}"][:, pos, :dims]
        finite = np.isfinite(raw).all(2)
        keep = finite.any(0)
        raw = raw[:, keep]
    ids = np.array(common)[keep]
    values = values[keep]
    # Explicit drug-by-drug physical mean serves as a separate implementation audit.
    averaged = np.stack(
        [m[np.isfinite(m).all(1)].astype(float).mean(0) for m in raw.transpose(1, 0, 2)]
    )
    matrix = np.abs(values - averaged[:, None, :]).mean(2)
    chemistry = pd.read_csv(
        folder / "chemistry.csv.gz", dtype=str, keep_default_na=False
    ).set_index("id", verify_integrity=True)
    ref = repeat_reference(raw, values, ids)
    if "method_mae" in ref:
        ref["method_mae"] = dict(zip(names, ref["method_mae"]))
    return names, matrix, chemistry.loc[ids, "scaffold"].to_numpy(), ref


def selection_sensitivity(history):
    rng = np.random.default_rng(2026120701)
    distributions = []
    for site in (7, 15):
        names, errors, scaffolds, _ = rebuild(history, site)
        med = names.index("statistical/calibration_median")
        groups, ix = np.unique(scaffolds, return_inverse=True)
        weights = rng.multinomial(
            len(groups), np.full(len(groups), 1 / len(groups)), size=6000
        )[:, ix]
        avg = weights @ errors / weights.sum(1)[:, None]
        distributions.append(avg / avg[:, med, None])
    ratios = np.mean(distributions, axis=0)
    winner = ratios.argmin(1)
    return {
        "draws": len(winner),
        "method_wins": {n: int(np.sum(winner == j)) for j, n in enumerate(names)},
        "interval": {
            n: np.quantile(ratios[:, j], [0.025, 0.975]).tolist()
            for j, n in enumerate(names)
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["selector", "external"])
    p.add_argument("root", type=Path)
    args = p.parse_args()
    root = args.root
    if args.stage == "selector":
        f = root / "historical_transfer"
        summary = selection_sensitivity(f)
        path = f / "independent_selection_sensitivity.json"
    else:
        verify_release(root)
        selection = json.loads(
            (root / "historical_transfer/external_nomination.json").read_text()
        )["method"]
        summary = {"nominee": selection, "panels": {}}
        for suite, sites in (
            ("historical_external", [42]),
            ("historical_external_7body", [41, 42]),
        ):
            f = root / suite
            for site in sites:
                names, err, groups, repeat = rebuild(f, site)
                scores = dict(zip(names, err.mean(0).tolist()))
                ranking = sorted(scores, key=lambda k: (scores[k], k))
                rival = next(k for k in ranking if k != selection)
                summary["panels"][f"{suite}/{site}"] = {
                    "issued_and_measured": len(err),
                    "scaffolds": len(set(groups)),
                    "method_count": len(names),
                    "mae": scores[selection],
                    "rank": ranking.index(selection) + 1,
                    "strongest_other": rival,
                    "rival_mae": scores[rival],
                    "all_mae": scores,
                    "repeat": repeat,
                }
        path = root / "historical_external/independent_review.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(path, flush=True)
