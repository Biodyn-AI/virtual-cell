"""Join independently measured fields with every frozen same-budget rival and report physical uncertainty."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_label_free_count_issue import SITES, digest, protected_json, selected_rows
from repeat_label_free_count_release import approve_release
from repeat_label_free_count_score import evaluate


def combine(banks, ids):
    names = []
    values = []
    for key, path in banks.items():
        with np.load(path, allow_pickle=False) as archive:
            if archive["ids"].tolist() != ids:
                raise ValueError(f"Physical prediction roster differs at {key}")
            names.extend(key + ":" + n for n in archive["names"].tolist())
            values.extend(archive["values"])
    if len(set(names)) != len(names):
        raise ValueError("Duplicate method name")
    return names, np.asarray(values)


def assistants(union, first, second):
    # Two source experts each reviewed initial fluorescence-assisted detector boxes.
    a, b, c = map(np.asarray, (union, first, second))
    return {
        "n": len(a),
        "reader1_vs_union_count_mae": float(np.abs(a - b).mean()),
        "reader2_vs_union_count_mae": float(np.abs(a - c).mean()),
        "between_reader_count_mae": float(np.abs(c - b).mean()),
        "between_reader_log_mae": float(np.abs(np.log2(1 + c) - np.log2(1 + b)).mean()),
        "identical_counts": int(np.sum(b == c)),
    }


def evaluate_site(stage, site, qualified, draws):
    release_hash = approve_release(stage)
    joint = json.loads((stage / "f47_joint_numeric_seal.json").read_text())
    root = stage / "source_release" / site
    physical = json.loads((root / "physical_release.json").read_text())
    if physical["joint_seal_sha256"] != release_hash:
        raise ValueError("Physical release predates numeric seal")
    qualifier = stage / "wageningen_source_qualification.json" if qualified else None
    rows = [r for r in selected_rows(stage, site, qualifier) if r["role"] == "held"]
    ids = [r["field"] for r in rows]
    groups = [r["group"] for r in rows]
    observed = []
    for i in ids:
        f = root / (i + ".json")
        if digest(f) != physical["fields"][i]:
            raise ValueError("Physical result changed")
        source = json.loads(f.read_text())
        if site == "Wageningen":
            measurement = json.loads(
                (root / "original_counts" / (i + ".json")).read_text()
            )
            source.update(
                count=measurement["count"], table_rows=measurement["author_table_rows"]
            )
        observed.append(source)
    bank_names = [
        "handcrafted",
        "foundation_handcrafted",
        "native",
        "foundation",
        "transfer",
    ]
    suffix = "_qualified" if qualified else ""
    sources = {
        k: stage / "stages" / (k + suffix) / site / "forecasts.npz" for k in bank_names
    }
    for k, path in sources.items():
        if str(path.relative_to(stage)) not in joint["files"]:
            raise ValueError("Unsealed method field " + k)
    names, values = combine(sources, ids)
    partial = {}
    extra_design = {}
    if site == "Wageningen":
        base = stage / "wageningen_author" / ("qualified" if qualified else "full")
        with np.load(base / "forecasts.npz", allow_pickle=False) as archive:
            if (
                archive["ids"].tolist() != ids
                or str((base / "forecasts.npz").relative_to(stage))
                not in joint["files"]
            ):
                raise ValueError(
                    "Missing physical roster for the original brightfield comparator"
                )
            for k, v in zip(archive["names"].tolist(), archive["values"]):
                if "extra_design" in k:
                    extra_design[k] = v
                elif np.isfinite(v).all():
                    names.append(k)
                    values = np.vstack([values, v])
                else:
                    partial[k] = v
    truth = {
        k: np.array([r[k] for r in observed])
        for k in ["count"]
        + (["reader1", "reader2"] if site == "Bangkok" else [])
        + (["table_rows"] if site == "Wageningen" else [])
    }
    chosen = "native:" + joint["nominees"]["native" + suffix]
    second = "transfer:" + joint["nominees"]["transfer" + suffix]
    output = {
        "site": site,
        "physical_counts": truth["count"].tolist(),
        "ids": ids,
        "groups": groups,
        "scope": "24 different acquisition dates and plates"
        if site == "Seattle"
        else (
            "three encoded wells with patient-to-well mapping unresolved"
            if site == "Bangkok"
            else "one plate, descriptive only"
        ),
        "release_sha256": release_hash,
        "reference_checksums": {i: physical["fields"][i] for i in ids},
        "analyses": {},
    }
    declared = [
        (chosen, 1, "original"),
        (chosen, 2, "two_nominees_primary"),
        (second, 2, "two_nominees_secondary"),
    ]
    for measurement, actual in truth.items():
        for name, family, label in declared:
            output["analyses"][measurement + "/" + label] = evaluate(
                names, values, actual, groups, name, draws=draws, nominee_tests=family
            )
    if site == "Wageningen":
        comparisons = {}
        for k, v in (partial | extra_design).items():
            ok = np.isfinite(v)
            comparisons[k] = {
                "fields": int(ok.sum()),
                "extra_design": k in extra_design,
            }
            if ok.any():
                comparisons[k]["all_methods_on_admissible_fields"] = evaluate(
                    names + [k],
                    np.vstack([values[:, ok], v[ok]]),
                    truth["count"][ok],
                    np.array(groups)[ok],
                    chosen,
                    draws=draws,
                )
        output["original_algorithm_coverage"] = comparisons
    if site == "Bangkok":
        output["reader_agreement"] = assistants(
            truth["count"], truth["reader1"], truth["reader2"]
        )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("site", choices=SITES)
    p.add_argument("--qualified", action="store_true")
    p.add_argument("--draws", type=int, default=1000000)
    a = p.parse_args()
    root = a.stage / "review"
    root.mkdir(exist_ok=True)
    target = root / (a.site + ("_qualified" if a.qualified else "") + ".json")
    protected_json(target, evaluate_site(a.stage, a.site, a.qualified, a.draws))
