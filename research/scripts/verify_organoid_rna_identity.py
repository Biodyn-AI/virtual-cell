"""Audit a changed organoid model identifier using only public basal RNA and metadata."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np


def compare_profiles(old, current):
    centered_old = old - old.mean(1, keepdims=True)
    centered_current = current - current.mean(1, keepdims=True)
    coefficient = (
        centered_old
        @ centered_current.T
        / (
            np.linalg.norm(centered_old, axis=1)[:, None]
            * np.linalg.norm(centered_current, axis=1)
        )
    )
    return {
        "pearson": coefficient,
        "rmse": np.sqrt(np.mean((old[:, None] - current[None]) ** 2, axis=-1)),
    }


def run(root, out):
    src = root / "source-archives"
    d = src / "2026-12-05-broad-organoid-rna-identity"
    m = src / "2026-12-05-broad-organoid-cohort-metadata"
    cross = sorted(
        csv.DictReader((m / "broad_organoid_26q3_crosswalk.csv").open()),
        key=lambda r: r["ScreenID"],
    )
    stable = np.array([r["ManuscriptModelID"] == r["ModelID"] for r in cross])
    idx = np.flatnonzero(~stable)
    assert len(cross) == 94 and len(idx) == 1
    target = idx[0]
    axis = json.loads((d / "axis_seal.json").read_text())
    features = {
        r["id"]: r["label"] for r in json.loads((d / "feature-ids.json").read_text())
    }
    request = json.loads((d / "request.json").read_text())
    assert (
        hashlib.sha256((d / "request.json").read_bytes()).hexdigest()
        == axis["request_sha256"]
    )
    with zipfile.ZipFile(src / "organoid-fitness-published/validation.zip") as z:

        def array(name, key):
            member = next(
                n
                for n in z.namelist()
                if n.endswith("/02_broad94_exploratory_transfer/inputs/" + name)
            )
            b = z.read(member)
            assert hashlib.sha256(b).hexdigest() == axis[key]
            return np.load(io.BytesIO(b))

        ids = array("external_model_ids.npy", "historical_model_ids_sha256")
        keys = array("expression_gene_keys.npy", "historical_expression_keys_sha256")
        values = array("X3D_expression.npy", "historical_X3D_expression_sha256")
    byid = {u: i for i, u in enumerate(ids)}
    old = values[[byid[r["ManuscriptModelID"]] for r in cross]].astype(float)
    eligible = [
        (i, x[7:])
        for i, x in enumerate(keys)
        if x.startswith("ENTREZ:")
        and x[7:] in features
        and np.isfinite(old[stable, i]).all()
    ]
    assert len(eligible) == len({g for _, g in eligible})
    eligible.sort(key=lambda t: (-old[stable, t[0]].var(), int(t[1])))
    columns = [a for a, _ in eligible[:512]]
    entrez = [g for _, g in eligible[:512]]
    old = old[:, columns]
    samples = [r["ModelID"] for r in cross]
    assert request["features"] == entrez and request["samples"] == samples
    with gzip.open(d / "rna_26q3_response.json.gz", "rt") as stream:
        values = json.load(stream)
    assert set(values) == set(entrez) and all(
        set(column) == set(samples) for column in values.values()
    )
    current = np.array([[values[g][u] for g in entrez] for u in samples], dtype=float)
    for name, expected in (
        ("current_fingerprint", current),
        ("historical_fingerprint", old),
    ):
        with np.load(d / (name + ".npz")) as z:
            assert (
                np.array_equal(expected, z["expression"])
                and list(z["entrez"]) == entrez
                and list(z["model"]) == samples
            )
    report = {
        "model_from": cross[target]["ManuscriptModelID"],
        "model_to": samples[target],
        "screen": cross[target]["ScreenID"],
        "screen_condition": cross[target]["ModelConditionID"],
        "matching_screen_condition": cross[target]["ModelConditionID"]
        == cross[target]["ManuscriptConditionID"],
        "eligible_genes": len(eligible),
        "fingerprint_genes": len(entrez),
        "stable_models": int(stable.sum()),
        "raw_max_abs_difference": float(abs(old[target] - current[target]).max()),
        "raw_mean_abs_difference": float(abs(old[target] - current[target]).mean()),
        "comparisons": {},
    }
    conditions = json.loads((m / "modelcondition_metadata.json").read_text())
    report["current_culture_conditions"] = {
        k: conditions["CellFormat"][k]
        for k, v in conditions["ModelID"].items()
        if v == samples[target]
    }
    for label, x, y in (
        ("raw", old, current),
        (
            "gene_standardized_on_93",
            (old - old[stable].mean(0)) / old[stable].std(0),
            (current - current[stable].mean(0)) / current[stable].std(0),
        ),
    ):
        for metric, mat in compare_profiles(x, y).items():
            order = np.argsort(-mat if metric == "pearson" else mat, axis=1)
            reverse = np.argsort(-mat if metric == "pearson" else mat, axis=0)[0]
            alternatives = [j for j in order[target] if j != target]
            report["comparisons"][label + "_" + metric] = dict(
                original_target_rank=int(np.where(order[target] == target)[0][0]) + 1,
                reverse_target_rank=int(
                    np.where(
                        np.argsort(
                            -mat[:, target] if metric == "pearson" else mat[:, target]
                        )
                        == target
                    )[0][0]
                )
                + 1,
                target_value=float(mat[target, target]),
                closest_alternative_model=samples[alternatives[0]],
                closest_alternative_value=float(mat[target, alternatives[0]]),
                stable_top1=int(np.sum(order[stable, 0] == np.arange(94)[stable])),
                stable_reverse_top1=int(
                    np.sum(reverse[stable] == np.arange(94)[stable])
                ),
                stable_diagonal_quantiles_0_10_50_90_100=np.quantile(
                    np.diag(mat)[stable], [0, 0.1, 0.5, 0.9, 1]
                ).tolist(),
            )
    report["sha256"] = {
        name: hashlib.sha256((d / name).read_bytes()).hexdigest()
        for name in (
            "request.json",
            "axis_seal.json",
            "feature-ids.json",
            "rna_26q3_response.json.gz",
            "current_fingerprint.npz",
            "historical_fingerprint.npz",
        )
    }
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    opt = parser.parse_args()
    run(opt.root, opt.output)
