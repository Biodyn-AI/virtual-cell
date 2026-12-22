"""Seal enriched isotope predictions at both physical institutions, then audit the full external field."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import connected
from repeat_turnover_perturbation_abundance_external import ARMS, F48, NOMINEE
from repeat_turnover_perturbation_external_score import (
    verify_release as external_release,
)
from repeat_turnover_perturbation_physical_audit import metrics, physical_effects
from repeat_turnover_perturbation_score import (
    assess,
    intervals,
    paired_bank,
    truth_arm,
    verify_files,
)
from repeat_turnover_sparse_source import save_json, save_npz
from scipy.stats import beta

ALPHA = 0.05 / (52 * 53)
CONTRACT = "checks/forecast_contract.json"
CONTRACT_SHA = "e8637d3a36b8e5f2b160b3918a9da7f27811268aa6d87d40108b3423b6600fa0"


def check_complete_roster(actual, expected):
    if sorted(actual) != sorted(expected) or len(set(actual)) != len(actual):
        raise ValueError("Method roster differs from the registered independent field")


def fixed_contract(root):
    if digest(root / CONTRACT) != CONTRACT_SHA:
        raise ValueError("External forecast contract changed")
    contract = json.loads((root / CONTRACT).read_text())
    verify_files(root, contract["sealed_prior_sources"])
    return contract


def combine_external(base, extra):
    if not all(np.array_equal(base[k], extra[k]) for k in ("ids", "anchors")):
        raise ValueError("Added forecasts have different genes")
    names = base["names"].tolist() + ["abundance/" + k for k in extra["names"]]
    values = np.c_[base["values"], extra["values"]]
    if (
        len(set(names)) != len(names)
        or values.shape != (len(base["ids"]), len(names))
        or not np.isfinite(values).all()
        or np.max(abs(values)) > 1
    ):
        raise ValueError("Invalid complete numeric bank")
    methods = dict(zip(names, values.T, strict=True))
    for label, other in (
        ("public_mean", "stack/direct_public_mean"),
        ("ridge", "classical/direct/ridge_32"),
        ("forest_768", "abundance/forest_768_leaf_6"),
    ):
        methods["blend/" + label] = (methods[NOMINEE] + methods[other]) / 2
    return {
        "ids": base["ids"],
        "anchors": base["anchors"],
        "names": np.array(list(methods)),
        "values": np.column_stack(list(methods.values())),
    }


def verify(root):
    path = root / "preseal.json"
    rec = json.loads(path.read_text())
    if (
        rec["family"] != 52
        or rec["nominee"] != NOMINEE
        or rec["alpha"] != ALPHA
        or set(rec["sites"]) != set(ARMS)
    ):
        raise ValueError("Changed external nomination")
    verify_files(root, rec["files"])
    verify_files(root.parent / F48, rec["sources"])
    contract = fixed_contract(root)
    if rec["files"].get(CONTRACT) != CONTRACT_SHA:
        raise ValueError("External release omitted the frozen contract")
    for roster in rec["sites"].values():
        check_complete_roster(roster["methods"], contract["methods"])
    return rec


def seal(root):
    if (root / "preseal.json").exists():
        return verify(root)
    source = root.parent / F48

    def opened():
        return (source / "release.json").exists() or any(
            (source / (a + "_truth.npz")).exists() for aa in ARMS.values() for a in aa
        )

    if opened():
        raise ValueError("Original external scores opened before the new field sealed")
    contract = fixed_contract(root)
    archive = {
        "registered_plan.md",
        CONTRACT,
        *contract["sealed_prior_sources"],
        *[str(p.relative_to(root)) for p in (root / "repro").glob("*.py")],
    }
    sources = {}
    roster = {}
    for site in ARMS:
        _, files = paired_bank(root, site, source)
        archive.update(str(p.relative_to(root)) for p in files)
        dependencies = json.loads((root / (site + "_source.json")).read_text())
        verify_files(source, dependencies["source"])
        sources.update(dependencies["source"])
        extra = root / "models" / (site + "_abundance.npz")
        with (
            np.load(extra) as x,
            np.load(root / "models" / (site + "_paired.npz")) as b,
        ):
            if len(x["names"]) != 8 or len(set(x["ids"]) & set(x["anchors"])):
                raise ValueError("Incomplete primary or alternative forest bank")
            issued = combine_external(b, x)
            check_complete_roster(issued["names"].tolist(), contract["methods"])
        dest = root / "models" / (site + "_issued.npz")
        save_npz(dest, issued)
        archive.update(
            str(p.relative_to(root))
            for p in (
                extra,
                dest,
                root / "checks" / (site + "_abundance_origin.json"),
                root / "checks" / (site + "_classical_origin.json"),
            )
        )
        roster[site] = {
            "issued": len(issued["ids"]),
            "calibrated": len(issued["anchors"]),
            "methods": issued["names"].tolist(),
        }
    if roster["dundee"]["methods"] != roster["swiss"]["methods"]:
        raise ValueError("External sites lost different competitors")
    rec = {
        "family": 52,
        "nominee": NOMINEE,
        "alpha": ALPHA,
        "utc": datetime.now(UTC).isoformat(),
        "prior_outcomes_absent": True,
        "sites": roster,
        "files": {f: digest(root / f) for f in sorted(archive)},
        "sources": sources,
    }
    if opened():
        raise ValueError("Original external release arrived during freeze")
    save_json(root / "preseal.json", rec)
    return verify(root)


def score(root):
    verify(root)
    original = root.parent / F48
    external_release(original)
    annotation = json.loads((original / "complexes.json").read_text())
    output = {}
    for site, arms in ARMS.items():
        with np.load(root / "models" / (site + "_issued.npz")) as z:
            genes, methods, pred = z["ids"], z["names"].tolist(), z["values"]
        who = methods.index(NOMINEE)
        c, p = [truth_arm(original, s, genes) for s in arms]
        matched = site == "swiss"
        res = assess(
            genes,
            pred,
            methods,
            c,
            p,
            annotation,
            NOMINEE,
            matched=matched,
            alpha=ALPHA,
        )
        y, within, counts, _ = physical_effects(c, p, matched)
        ok = np.isfinite(y)
        if all(r["lower_family"] > 0 for r in res["uncertainty"].values()):
            for name, blocks in (
                ("gene", genes[ok]),
                ("connected_complex", connected(genes[ok], annotation)),
            ):
                audit = intervals(
                    c[ok],
                    p[ok],
                    pred[ok],
                    blocks,
                    who,
                    262144,
                    matched,
                    alpha=ALPHA,
                    audit_tail=True,
                )
                bad = audit["nonpositive_margin_draws"]
                audit["upper95_tail_probability"] = (
                    float(beta.ppf(0.95, bad + 1, audit["draws"] - bad))
                    if bad < audit["draws"]
                    else 1.0
                )
                res["uncertainty"][name] = audit
        res["advantage"] = all(
            v["lower_family"] > 0 and v.get("upper95_tail_probability", 1.0) < ALPHA
            for v in res["uncertainty"].values()
        )
        if matched:
            res["true_within_donor"] = {
                str(k): {
                    "genes": int((np.array(counts) >= k).sum()),
                    "all": metrics(pred, within, methods, np.array(counts) >= k),
                }
                for k in (1, 2)
            }
        output[site] = res
    save_json(
        root / "scores.json",
        {
            "family": 52,
            "nominee": NOMINEE,
            "preseal_sha256": digest(root / "preseal.json"),
            "external_release_sha256": digest(original / "release.json"),
            "sites": output,
            "repeatable_advantage": all(v["advantage"] for v in output.values()),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=("seal", "score"))
    a = cli.parse_args()
    {"seal": seal, "score": score}[a.stage](a.root)
