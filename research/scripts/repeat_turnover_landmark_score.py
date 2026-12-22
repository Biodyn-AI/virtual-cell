"""Seal equal-input two-landmark protein predictions and compare held physical assays."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_graph_score import connected
from repeat_turnover_landmark_boost import boosted_names
from repeat_turnover_landmark_predict import (
    NOMINEE,
    PUBLIC,
    assay_inputs,
    classical_names,
    public_names,
)
from repeat_turnover_landmark_source import F48, HOURS
from repeat_turnover_perturbation_external_score import (
    verify_release as previous_release,
)
from repeat_turnover_perturbation_projection import ARMS
from repeat_turnover_perturbation_score import assess, intervals, verify_files
from repeat_turnover_sparse_source import save_json, save_npz
from scipy.stats import beta

ALPHA = 0.05 / (55 * 56)
TASKS = ("classical", "boosted", *PUBLIC)
BLENDS = (
    "stack/public_mean",
    "stack/public_median",
    "stack/public_and_nominee",
    "stack/public_and_ridge",
)
CODE = (
    "repeat_turnover_landmark_source.py",
    "repeat_turnover_landmark_predict.py",
    "repeat_turnover_landmark_boost.py",
    "repeat_turnover_landmark_run.py",
    "repeat_turnover_landmark_score.py",
)


def registered_names(task):
    if task == "classical":
        return classical_names()
    if task == "boosted":
        return boosted_names()
    return public_names(task)


def assemble(banks, ids, anchors):
    if (
        set(banks) != set(TASKS)
        or len(set(ids)) != len(ids)
        or len(set(anchors)) != len(anchors)
        or set(ids) & set(anchors)
    ):
        raise ValueError("Missing complete task field or disjoint gene axis")
    methods = {}
    for task in TASKS:
        bank = banks[task]
        names = bank["names"].tolist()
        values = bank["values"]
        expected = registered_names(task)
        if sorted(names) != sorted(expected):
            raise ValueError("Missing or repeated registered method roster")
        if not np.array_equal(bank["ids"], ids) or not np.array_equal(
            bank["anchors"], anchors
        ):
            raise ValueError("Mismatched gene or calibration axis")
        if (
            values.shape != (len(ids), len(names))
            or not np.isfinite(values).all()
            or np.max(abs(values)) > 1
        ):
            raise ValueError("Invalid signed predictions")
        methods.update(
            {task + "/" + k: v for k, v in zip(names, values.T, strict=True)}
        )
    med = np.column_stack([methods[k + "/direct/median"] for k in PUBLIC])
    methods[BLENDS[0]] = np.mean(med, axis=1)
    methods[BLENDS[1]] = np.median(med, axis=1)
    methods[BLENDS[2]] = (methods[BLENDS[0]] + methods[NOMINEE]) / 2
    methods[BLENDS[3]] = (methods[BLENDS[0]] + methods["classical/direct/ridge_32"]) / 2
    names = sorted(methods)
    return {
        "ids": ids,
        "anchors": anchors,
        "names": np.array(names),
        "values": np.column_stack([methods[n] for n in names]),
    }


def original_distributions(root):
    packages = json.loads((root / "checks/boosted_wheels.json").read_text())
    expected = {
        (package, system)
        for package in ("catboost", "lightgbm", "xgboost")
        for system in ("mac", "linux")
    }
    if (
        len(packages) != len(expected)
        or {(p["name"], p["platform"]) for p in packages} != expected
    ):
        raise ValueError("Missing a registered original boosted distribution")
    paths = []
    for p in packages:
        name = p["file"]
        if Path(name).name != name or not name.endswith(".whl"):
            raise ValueError("Invalid distribution filename")
        relative = "runtime_wheels/" + name
        if digest(root / relative) != p["sha256"]:
            raise ValueError(
                "Original boosted distribution differs from the PyPI digest"
            )
        paths.append(relative)
    return paths


def required(root):
    paths = {
        "registered_plan.md",
        "competitor_extension.md",
        "checks/published_assets.json",
        "checks/boosted_wheels.json",
        *original_distributions(root),
        "complexes.json",
        *[str(p.relative_to(root)) for p in (root / "repro").glob("*.py")],
        *["repro/" + x for x in CODE],
    }
    for s in HOURS:
        paths.update(
            s + "_" + k + "." + ext
            for k in ("early", "local")
            for ext in ("json", "npz")
        )
        paths.update(
            "models/" + s + "_" + k + "." + ext
            for k in TASKS
            for ext in ("json", "npz")
        )
        paths.add("models/" + s + "_issued.npz")
    return paths


def opened(root):
    original = root.parent / F48
    return (
        (original / "release.json").exists()
        or any(
            (original / (a + "_truth.npz")).exists() for aa in ARMS.values() for a in aa
        )
        or any((root / (s + "_truth.npz")).exists() for s in HOURS)
    )


def verify_release(root):
    r = json.loads((root / "release.json").read_text())
    if (
        r["family"] != 55
        or r["alpha"] != ALPHA
        or r["nominee"] != NOMINEE
        or set(r["sites"]) != set(HOURS)
        or set(r["files"]) != required(root)
    ):
        raise ValueError("Changed family 55 source, method, or coverage")
    verify_files(root, r["files"])
    return r


def seal(root):
    if (root / "release.json").exists():
        return verify_release(root)
    if opened(root):
        raise ValueError(
            "Physical held target reached before complete two-site forecast field"
        )
    complete = {}
    for s in HOURS:
        with (
            np.load(root / (s + "_local.npz")) as loc,
            np.load(root / (s + "_early.npz")) as e,
        ):
            _, _, fit, held = assay_inputs(e, loc)
            ids = e["ids"]
        banks = {}
        source = {k: digest(root / (s + "_" + k + ".npz")) for k in ("early", "local")}
        for task in TASKS:
            path = root / "models" / (s + "_" + task + ".npz")
            origin = json.loads(path.with_suffix(".json").read_text())
            if (
                origin["numeric_sha256"] != digest(path)
                or origin["inputs"] != source
                or (origin["family"], origin["site"], origin["task"]) != (55, s, task)
            ):
                raise ValueError("Changed input or forecast provenance")
            with np.load(path) as b:
                banks[task] = dict(b)
        full = assemble(banks, ids[held], ids[fit])
        save_npz(root / "models" / (s + "_issued.npz"), full)
        complete[s] = {
            "issued": int(held.sum()),
            "fit": int(fit.sum()),
            "methods": full["names"].tolist(),
        }
    if complete["zurich"]["methods"] != complete["dundee"]["methods"]:
        raise ValueError("Different receiving comparator sets")
    receipt = {
        "family": 55,
        "nominee": NOMINEE,
        "alpha": ALPHA,
        "utc": datetime.now(UTC).isoformat(),
        "prior_dundee_outcome_absent": True,
        "sites": complete,
        "files": {f: digest(root / f) for f in sorted(required(root))},
    }
    if opened(root):
        raise ValueError("Physical outcome opened during numerical freeze")
    save_json(root / "release.json", receipt)
    return verify_release(root)


def score(root):
    verify_release(root)
    previous_release(root.parent / F48)
    annotation = json.loads((root / "complexes.json").read_text())
    report = {}
    for s in HOURS:
        truth = root / (s + "_truth.npz")
        if (
            digest(truth)
            != json.loads(truth.with_suffix(".json").read_text())["sha256"]
        ):
            raise ValueError("Unverified late physical response")
        with np.load(root / "models" / (s + "_issued.npz")) as p, np.load(truth) as t:
            genes, methods, pred = p["ids"], p["names"].tolist(), p["values"]
            ix = {g: i for i, g in enumerate(t["ids"])}
            if (
                len(ix) != len(t["ids"])
                or set(genes) != set(t["ids"][~t["anchor"]])
                or np.isfinite(t["physical"][t["anchor"]]).any()
            ):
                raise ValueError("Wrong late gene identities or role mask")
            control, treated = np.moveaxis(t["physical"][[ix[g] for g in genes]], 1, 0)
        row = assess(
            genes,
            pred,
            methods,
            control,
            treated,
            annotation,
            NOMINEE,
            matched=False,
            alpha=ALPHA,
        )
        keep = np.isfinite(control).any(1) & np.isfinite(treated).any(1)
        if all(v["lower_family"] > 0 for v in row["uncertainty"].values()):
            for name, blocks in (
                ("gene", genes[keep]),
                ("connected_complex", connected(genes[keep], annotation)),
            ):
                audit = intervals(
                    control[keep],
                    treated[keep],
                    pred[keep],
                    blocks,
                    methods.index(NOMINEE),
                    262144,
                    False,
                    alpha=ALPHA,
                    audit_tail=True,
                )
                bad = audit["nonpositive_margin_draws"]
                n = audit["draws"]
                audit["upper95_tail_probability"] = (
                    float(beta.ppf(0.95, bad + 1, n - bad)) if bad < n else 1
                )
                row["uncertainty"][name] = audit
        row["advantage"] = all(
            v["lower_family"] > 0 and v.get("upper95_tail_probability", 1.0) < ALPHA
            for v in row["uncertainty"].values()
        )
        row["truth_sha256"] = digest(truth)
        report[s] = row
    save_json(
        root / "scores.json",
        {
            "family": 55,
            "nominee": NOMINEE,
            "numerical_release_sha256": digest(root / "release.json"),
            "sites": report,
            "repeatable_advantage": all(v["advantage"] for v in report.values()),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=("seal", "score"))
    opt = cli.parse_args()
    {"seal": seal, "score": score}[opt.stage](opt.root)
