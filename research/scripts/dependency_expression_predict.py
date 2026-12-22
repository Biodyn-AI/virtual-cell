"""Apply the CTRPv2 target-expression predictor to a named pilot table."""

import argparse
import csv
from pathlib import Path
import shutil
import tarfile
import numpy as np
from dependency_expression import produce


def predict(folder, source, output):
    with np.load(folder / "training.npz") as train:
        d = dict(train)
    cr = [f"fitness:{g}" for g in d["pilot"]]
    rna = [f"rna:{g}" for g in d["gene_names"]]
    with source.open(newline="") as stream:
        r = csv.DictReader(stream, delimiter="\t")
        cols = r.fieldnames or []
        if len(set(cols)) != len(cols) or set(cols) != {"sample", "tissue", *cr, *rna}:
            raise ValueError("Mismatch in named input measurements")
        rows = list(r)
    samples = np.array([v["sample"].strip() for v in rows])
    if not len(rows) or "" in samples or len(set(samples)) != len(rows):
        raise ValueError("Provide nonempty unique sample IDs")
    if set(samples) & set(d["patients"]):
        raise ValueError("Use a new sample ID outside the training roster")

    def matrix(names):
        x = np.array(
            [
                [
                    float(r[g])
                    if r[g].strip().lower() not in ("", "nan", "na")
                    else np.nan
                    for g in names
                ]
                for r in rows
            ]
        )
        if np.isinf(x).any() or np.any(np.isfinite(x).mean(1) < 0.9):
            raise ValueError("At least 90% of each input modality must be finite")
        return x

    extra = {
        "patients": samples,
        "x": matrix(cr).astype("f4"),
        "expression": matrix(rna).astype("f4"),
        "tissue": np.array([r["tissue"].strip() or "Unspecified" for r in rows]),
        "ids": samples,
        "bucket": np.full(len(rows), 9),
        "training": np.full(len(rows), False),
    }
    for k, v in extra.items():
        d[k] = np.concatenate((d[k], v))
    forecast = produce(d)
    arr = forecast["forecasts"][list(forecast["names"]).index("coupled_expression")]
    with output.open("w", newline="") as stream:
        w = csv.writer(stream, delimiter="\t")
        w.writerow(["sample", *d["drugs"]])
        w.writerows([s, *row] for s, row in zip(samples, arr))


def export(folder):
    dest = folder / "portable"
    dest.mkdir(exist_ok=True)
    with np.load(folder / "inputs.npz") as f:
        d = dict(f)
        train = d["training"]
        for k in ["patients", "x", "expression", "tissue", "ids", "bucket", "training"]:
            d[k] = d[k][train]
        np.savez_compressed(dest / "training.npz", **d)
        i = np.flatnonzero(~train)[0]
        with (dest / "example.tsv").open("w", newline="") as stream:
            w = csv.writer(stream, delimiter="\t")
            w.writerow(
                [
                    "sample",
                    "tissue",
                    *[f"fitness:{g}" for g in f["pilot"]],
                    *[f"rna:{g}" for g in f["gene_names"]],
                ]
            )
            w.writerow(
                [f["patients"][i], f["tissue"][i], *f["x"][i], *f["expression"][i]]
            )
    for name in [
        "dependency_expression_predict.py",
        "dependency_expression.py",
        "superiority_dependency_bridge.py",
    ]:
        shutil.copyfile(Path(__file__).with_name(name), dest / name)
    shutil.copyfile(folder / "drug_annotations.tsv", dest / "drug_annotations.tsv")
    (dest / "README.md").write_text(
        "# CTRPv2 drug response\n\nSupply baseline RNA in DepMap 24Q4 log2(TPM+1) units, Chronos gene-effect values, a sample ID, and OncoTree lineage. In Python with NumPy, SciPy and scikit-learn, run `python dependency_expression_predict.py predict . example.tsv estimates.tsv`. Outputs are original CTRPv2 concentration-curve areas for the named Broad master compound IDs. Training data in the archive support deterministic refitting.\n"
    )
    arc = folder / "dependency_expression_predictor.tar.gz"
    with tarfile.open(arc, "w:gz") as f:
        for i in sorted(dest.iterdir()):
            if i.is_file():
                f.add(i, arcname=i.name)
    print(arc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="action", required=True)
    a = s.add_parser("export")
    a.add_argument("folder", type=Path)
    a = s.add_parser("predict")
    a.add_argument("folder", type=Path)
    a.add_argument("source", type=Path)
    a.add_argument("output", type=Path)
    args = p.parse_args()
    if args.action == "export":
        export(args.folder)
    else:
        predict(args.folder, args.source, args.output)
