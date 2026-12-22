"""Seal and compare two preselected virtual-cell forecasts across the new receiving laboratories."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_peptide_turnover_mixed_review import combined
from repeat_peptide_turnover_transfer_fit import PUBLIC
from repeat_peptide_turnover_transfer_fit import TASKS as PEPTIDE_TASKS
from repeat_peptide_turnover_transfer_score import PRIMARY, evaluate, validate_bank
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_fit import TASKS
from repeat_turnover_multichemistry_score import NOMINEE, collect
from repeat_turnover_sparse_source import save_npz
from repeat_turnover_transfer37_source import PANELS

ALPHA = 0.05 / (37 * 38 * 2)


def verify_structure(record):
    if (
        record["family"] != 37
        or record["nominees"] != [NOMINEE, PRIMARY]
        or record["per_nominee_alpha"] != ALPHA
        or set(record["sites"]) != set(PANELS)
    ):
        raise ValueError("Incomplete external transfer or altered nomination")
    if any(
        v["held"] < 1 or v["lower"] < 38 or v["peptide"] < 16
        for v in record["sites"].values()
    ):
        raise ValueError("Missing physical cohort or comparator family")


def required_paths(root):
    paths = {
        "registered_plan.md",
        "source_registration.json",
        "complexes.json",
        "model_provenance.json",
        "donor_controls_plan.md",
        "repro/repeat_turnover_transfer37_source.py",
        "repro/repeat_turnover_transfer37_fit.py",
        "repro/repeat_turnover_transfer37_score.py",
        "repro/repeat_turnover_transfer37_run.py",
    }
    paths.update(
        str(p.relative_to(root))
        for p in (root / "repro").glob("*.py")
        if not p.name.startswith(".")
    )
    for site in PANELS:
        paths.update(
            site + suffix for suffix in ("_local.npz", "_local.json", "_blind.npz")
        )
        lower_stem = "models/" + site + "_"
        paths.update(
            lower_stem + name
            for name in (
                "features.npz",
                "native_review.json",
                "donor_controls.npz",
                "donor_controls.json",
                "issued.npz",
            )
        )
        paths.update(lower_stem + task + ".npz" for task in TASKS)
        pep_stem = "peptide/models/" + site + "_"
        paths.add(pep_stem + "issued.npz")
        paths.update(
            pep_stem + name + ext
            for name in ("peptides", "time_controls", *PEPTIDE_TASKS)
            for ext in (".npz", ".json")
        )
    return paths


def lower(root, site):
    collect(root, site)
    p = root / "models"
    source = root / (site + "_local.npz")
    with (
        np.load(source) as s,
        np.load(p / (site + "_donor_controls.npz")) as donor,
        np.load(p / (site + "_issued.npz")) as bank,
    ):
        tr = s["anchor"] & np.isfinite(s["late_cal"]).any(1)
        if (
            not np.array_equal(donor["train_ids"], s["ids"][tr])
            or NOMINEE not in bank["names"]
        ):
            raise ValueError("Donor training split or original nomination differs")
        return s["ids"][~s["anchor"]], s["ids"][tr], len(bank["names"])


def peptides(root, site, ids, anchors):
    p = root / "peptide/models"
    panel = p / (site + "_peptides.npz")
    if (
        digest(panel)
        != json.loads(panel.with_suffix(".json").read_text())["matrix_sha256"]
    ):
        raise ValueError("Peptide feature matrix changed")
    methods = {}
    for task in PEPTIDE_TASKS:
        b = p / (site + "_" + task + ".npz")
        rec = b.with_suffix(".json")
        receipt = json.loads(rec.read_text())
        if (
            not receipt["holdout_closed"]
            or receipt["forecast_sha256"] != digest(b)
            or receipt["panel_sha256"] != digest(panel)
        ):
            raise ValueError("Unsealed external peptide component")
        with np.load(b) as bank:
            validate_bank(bank, ids, anchors)
            methods.update(
                {
                    task + "/" + n: v
                    for n, v in zip(bank["names"], bank["values"].T, strict=True)
                }
            )
    med = np.column_stack([methods[k + "/direct/median"] for k in PUBLIC])
    methods["blend/public_mean"] = med.mean(1)
    methods["blend/public_median"] = np.median(med, axis=1)
    methods["blend/public_and_prior"] = (
        methods["blend/public_mean"] + methods[PRIMARY]
    ) / 2
    names = sorted(methods)
    out = p / (site + "_issued.npz")
    save_npz(
        out,
        {
            "ids": ids,
            "anchors": anchors,
            "names": np.array(names),
            "values": np.column_stack([methods[n] for n in names]),
        },
    )
    t = p / (site + "_time_controls.npz")
    if digest(t) != json.loads(t.with_suffix(".json").read_text())["predictions"]:
        raise ValueError("Time-only comparator data changed")
    with np.load(t) as extra:
        validate_bank(extra, ids, anchors)
        if len(extra["names"]) != 15:
            raise ValueError("Incorrect historical time comparator count")
    return len(names) + 15


def seal(root):
    if (root / "release.json").exists():
        return verify_release(root)
    if any((root / (s + "_truth.npz")).exists() for s in PANELS):
        raise ValueError("A held cohort was already decoded")
    sites = {}
    for site in PANELS:
        ids, anchors, n = lower(root, site)
        sites[site] = {
            "held": len(ids),
            "anchors": len(anchors),
            "lower": n,
            "peptide": peptides(root, site, ids, anchors),
        }
    rec = {
        "family": 37,
        "utc": datetime.now(UTC).isoformat(),
        "per_nominee_alpha": ALPHA,
        "nominees": [NOMINEE, PRIMARY],
        "sites": sites,
        "sha256": {p: digest(root / p) for p in sorted(required_paths(root))},
    }
    verify_structure(rec)
    immutable(root / "release.json", rec)
    return verify_release(root)


def verify_release(root):
    rec = json.loads((root / "release.json").read_text())
    verify_structure(rec)
    if set(rec["sha256"]) != required_paths(root):
        raise ValueError(
            "External transfer gate differs from the required forecast and source roster"
        )
    for p, h in rec["sha256"].items():
        if digest(root / p) != h:
            raise ValueError("External transfer gate hash changed: " + p)
    return rec


def score(root):
    rec = verify_release(root)
    annotations = json.loads((root / "complexes.json").read_text())
    out = {
        "family": 37,
        "release_sha256": digest(root / "release.json"),
        "per_nominee_alpha": ALPHA,
        "sites": {},
    }
    for site in PANELS:
        with (
            np.load(root / (site + "_local.npz")) as s,
            np.load(root / (site + "_truth.npz")) as truth,
            np.load(root / "models" / (site + "_issued.npz")) as lo,
            np.load(root / "peptide/models" / (site + "_issued.npz")) as pep,
            np.load(root / "peptide/models" / (site + "_time_controls.npz")) as extra,
        ):
            q = ~s["anchor"]
            ids = s["ids"][q]
            if (
                not np.array_equal(s["ids"], truth["ids"])
                or not np.array_equal(truth["physical"], s["physical"])
                or not np.array_equal(lo["ids"], ids)
                or np.isfinite(truth["late"][~q]).any()
            ):
                raise ValueError("Released source or assay roles differ")
            names, bank = combined(pep, extra, lo)
            claims = {}
            for name, xx, field, nom in (
                ("lower", lo["values"], lo["names"].tolist(), NOMINEE),
                ("peptide_all_budgets", bank, names, PRIMARY),
            ):
                claims[name] = {
                    "names": field,
                    "summary": evaluate(
                        truth["late"][q],
                        xx,
                        field,
                        ids,
                        s["condition"],
                        s["physical"],
                        annotations,
                        6000,
                        nominee=nom,
                        alpha=ALPHA,
                    ),
                }
            out["sites"][site] = {
                "evaluations": claims,
                "selection": rec["sites"][site],
                "truth_sha256": digest(root / (site + "_truth.npz")),
            }
    immutable(root / "scores.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=["seal", "verify", "score"])
    args = cli.parse_args()
    {"seal": seal, "verify": verify_release, "score": score}[args.stage](args.root)
