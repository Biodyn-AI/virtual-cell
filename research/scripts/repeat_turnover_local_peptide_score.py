"""Freeze all higher-budget forecasts and measure their absolute utility against both previous budgets."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_peptide_turnover_mixed_review import combined
from repeat_peptide_turnover_transfer_score import evaluate, validate_bank
from repeat_turnover_external_data import digest
from repeat_turnover_local_peptide_fit import NOMINEE, TASKS
from repeat_turnover_local_peptide_source import ORIGINAL, SITES
from repeat_turnover_sparse_source import save_npz
from repeat_turnover_transfer37_score import verify_release as previous_release

ALPHA = 0.05 / (40 * 41)


def tie(names, values, w):
    key = f"paired/fixed/detection_{w}/peptide_0.5"
    if key not in names or not np.array_equal(
        values[:, names.index(NOMINEE)], values[:, names.index(key)]
    ):
        raise ValueError(
            "The chosen site-global prediction must exactly equal the registered fixed rule"
        )
    return key


def required(root):
    paths = {
        "registered_plan.md",
        "nomination.json",
        "checks/early_intensity_validation.json",
    }
    paths.update(
        str(p.relative_to(root))
        for p in (root / "repro").glob("*.py")
        if not p.name.startswith(".")
    )
    paths.update(
        "repro/repeat_turnover_local_peptide_" + m + ".py"
        for m in ("run", "source", "fit", "score")
    )
    for s in SITES:
        paths.update(s + "_peptides" + ext for ext in (".json", ".npz"))
        paths.update(
            "models/" + s + "_" + t + ext for t in TASKS for ext in (".json", ".npz")
        )
        paths.update("models/" + s + "_" + m + ".npz" for m in ("shared", "issued"))
    return paths


def seal(root):
    previous = root.parent / ORIGINAL
    if (root / "release.json").exists():
        return verify(root)
    if (previous / "release.json").exists() or any(
        (previous / (s + "_truth.npz")).exists() for s in SITES
    ):
        raise ValueError("The receiving forecast deadline has passed")
    record = json.loads((root / "nomination.json").read_text())
    if record["registered_nominee"] != NOMINEE or any(
        r["development_qualifies"] for r in record["development"].values()
    ):
        raise ValueError("Altered development decision")
    sites = {}
    ext = {}
    for s in SITES:
        p = root / (s + "_peptides.npz")
        scope = previous / (s + "_local.npz")
        hist = previous / "peptide/models" / (s + "_peptides.npz")
        shared = root / "models" / (s + "_shared.npz")
        for a in (
            scope,
            hist,
            previous / "model_provenance.json",
            previous / "source_registration.json",
        ):
            ext[str(a.relative_to(root.parent))] = digest(a)
        with np.load(scope) as x, np.load(shared) as z:
            query = x["ids"][~x["anchor"]]
            anchors = x["ids"][x["anchor"] & np.isfinite(x["late_cal"]).any(1)]
            weights = np.unique(z["global_weight"])
            if len(weights) != 1 or np.isfinite(x["late_cal"][~x["anchor"]]).any():
                raise ValueError("Selected global blend or local mask differs")
        methods = {}
        for t in TASKS:
            file = root / "models" / f"{s}_{t}.npz"
            receipt = json.loads(file.with_suffix(".json").read_text())
            if (
                not receipt["prior_holdout_closed"]
                or digest(file) != receipt["issued_sha256"]
            ):
                raise ValueError("An equal-input numerical signature differs")
            expected = (
                {
                    "raw": digest(p),
                    "old": digest(hist),
                    "learned_shared_design": digest(shared),
                }
                if t == "paired"
                else {"shared": digest(shared)}
            )
            if receipt["inputs"] != expected:
                raise ValueError("The matched predictor budget changed")
            with np.load(file) as b:
                validate_bank(b, query, anchors)
                methods.update(
                    {
                        t + "/" + n: v
                        for n, v in zip(b["names"], b["values"].T, strict=True)
                    }
                )
        names = sorted(methods)
        values = np.column_stack([methods[n] for n in names])
        bound = tie(names, values, float(weights[0]))
        dest = root / "models" / (s + "_issued.npz")
        save_npz(
            dest,
            {
                "ids": query,
                "anchors": anchors,
                "names": np.asarray(names),
                "values": values,
            },
        )
        sites[s] = {
            "issued": len(query),
            "measured_calibrators": len(anchors),
            "methods": len(names),
            "fixed_equivalent": bound,
            "weight": float(weights[0]),
        }
    sha = {k: digest(root / k) for k in sorted(required(root))}
    if (previous / "release.json").exists():
        raise ValueError("The prior receiving gate closed during verification")
    immutable(
        root / "release.json",
        {
            "utc": datetime.now(UTC).isoformat(),
            "family": 40,
            "alpha": ALPHA,
            "nominee": NOMINEE,
            "prior_holdout_closed": True,
            "sites": sites,
            "sha256": sha,
            "previous_inputs": ext,
        },
    )
    return verify(root)


def verify(root):
    rec = json.loads((root / "release.json").read_text())
    if (
        rec["family"] != 40
        or rec["nominee"] != NOMINEE
        or not rec["prior_holdout_closed"]
        or set(rec["sites"]) != set(SITES)
        or set(rec["sha256"]) != required(root)
    ):
        raise ValueError("Incomplete higher-budget scientific freeze")
    for p, h in rec["sha256"].items():
        if digest(root / p) != h:
            raise ValueError("Frozen component changed: " + p)
    for p, h in rec["previous_inputs"].items():
        if digest(root.parent / p) != h:
            raise ValueError("Earlier source changed: " + p)
    return rec


def score(root):
    newer = verify(root)
    original = root.parent / ORIGINAL
    previous_release(original)
    annotations = json.loads((original / "complexes.json").read_text())
    out = {
        "nominee": NOMINEE,
        "F40_release": digest(root / "release.json"),
        "F37_release": digest(original / "release.json"),
        "sites": {},
        "all_competitor_superiority_possible": False,
    }
    for s in SITES:
        with (
            np.load(original / (s + "_truth.npz")) as truth,
            np.load(original / (s + "_local.npz")) as loc,
            np.load(original / "models" / (s + "_issued.npz")) as lower,
            np.load(original / "peptide/models" / (s + "_issued.npz")) as pep,
            np.load(original / "peptide/models" / (s + "_time_controls.npz")) as clock,
            np.load(root / "models" / (s + "_issued.npz")) as own,
        ):
            q = ~loc["anchor"]
            ids = loc["ids"][q]
            if (
                not np.array_equal(loc["ids"], truth["ids"])
                or np.isfinite(truth["late"][~q]).any()
                or not np.array_equal(own["ids"], ids)
            ):
                raise ValueError("Authorized physical roles differ")
            old_names, old = combined(pep, clock, lower)
            old_names = ["previous/" + v for v in old_names]
            names = own["names"].tolist()
            our = own["values"]
            bound = tie(names, our, newer["sites"][s]["weight"])
            scopes = {
                "all_methods": (names + old_names, np.column_stack([our, old])),
                "against_previous_budgets": (
                    [NOMINEE] + old_names,
                    np.column_stack([our[:, names.index(NOMINEE)], old]),
                ),
            }
            reports = {}
            for key, (field, values) in scopes.items():
                reports[key] = evaluate(
                    truth["late"][q],
                    values,
                    field,
                    ids,
                    loc["condition"],
                    loc["physical"],
                    annotations,
                    6000,
                    nominee=NOMINEE,
                    alpha=ALPHA,
                )
            out["sites"][s] = {
                "fixed_equivalent": bound,
                "truth_sha256": digest(original / (s + "_truth.npz")),
                "scopes": reports,
            }
    immutable(root / "scores.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=("seal", "verify", "score"))
    a = cli.parse_args()
    {"seal": seal, "verify": verify, "score": score}[a.stage](a.root)
