"""Run a frozen drug-response policy on named 16-measurement cell-line pilots."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import tarfile

import numpy as np

from multitask_drug import (
    base_forecasts,
    checksum,
    correct_offset,
    hash_id,
    historical_logit_offset,
)
from superiority_drug import expanded
from superiority_drug_copula import copula_members


def offsets(history):
    x, y, t, g = (history[k] for k in ("X", "Y", "tissues", "patients"))
    oof = {k: np.empty_like(y) for k in ("logit_96", "shared_logit")}
    fold = np.empty(len(g), int)
    fold[np.argsort([hash_id(v) for v in g])] = np.arange(len(g)) % 4
    for f in range(4):
        hold = fold == f
        preds = base_forecasts(
            x[~hold], y[~hold], t[~hold], g[~hold], x[hold], t[hold], bounded=True
        )
        for k in oof:
            oof[k][hold] = preds[k]
    return {k: historical_logit_offset(y, v).tolist() for k, v in oof.items()}


def model(folder, x, tissues):
    metadata = json.loads((folder / "model.json").read_text())
    with np.load(folder / "history.npz", allow_pickle=False) as history:
        if metadata["kind"] == "copula":
            bank = copula_members(
                history["X"], history["Y"], history["tissues"], x, tissues
            )
            for k, v in metadata["offsets"].items():
                bank[k + "_corrected"] = bank[k] + np.asarray(v)
        else:
            bank = expanded(
                history["X"],
                history["Y"],
                history["tissues"],
                history["patients"],
                x,
                tissues,
            )
            for k, v in metadata["offsets"].items():
                bank[k + "_corrected"] = correct_offset(bank[k], np.asarray(v))
        return sum(
            np.asarray(w) * bank[k] for k, w in metadata["weights"].items()
        ).astype("float32")


def read_tsv(folder, path):
    with np.load(folder / "history.npz") as h:
        names = [str(k) for k in h["pilots"]]
    with path.open(newline="") as inp:
        reader = csv.DictReader(inp, delimiter="\t")
        cols = reader.fieldnames or []
        if len(set(cols)) != len(cols) or set(cols) != {"sample_id", "tissue", *names}:
            raise ValueError(
                f"The TSV requires sample_id, tissue and exactly these pilot columns: {names}"
            )
        rows = list(reader)
    ids = [r["sample_id"].strip() for r in rows]
    if not ids or "" in ids or len(set(ids)) != len(ids):
        raise ValueError("Provide nonempty unique sample IDs")
    x = np.array(
        [
            [
                float(r[k]) if r[k].strip() not in ("", "NA", "nan") else np.nan
                for k in names
            ]
            for r in rows
        ]
    )
    if np.isinf(x).any() or (np.isfinite(x).sum(axis=1) < 12).any():
        raise ValueError("Provide at least 12 finite values per sample")
    return ids, x, np.array([r["tissue"].strip() or "Unspecified" for r in rows])


def export(study, assay):
    source = (
        study / assay
        if assay in ("gdsc2", "prism")
        else study / "primary/supervised_cv"
    )
    pack = source / "portable"
    pack.mkdir(exist_ok=True)
    key = "adapted_copula" if assay == "primary" else "robust_stack"
    file = source / ("combined_copula.npz" if assay == "primary" else "test_frozen.npz")
    qfile = source / ("combined.npz" if assay == "primary" else "test.npz")
    src = Path(__file__).resolve().parent
    with (
        np.load(source / "history.npz") as h,
        np.load(file) as predictions,
        np.load(qfile) as q,
    ):
        cal = json.loads(str(predictions["weight_json"]))
        kind = "copula" if key == "adapted_copula" else "robust"
        meta = dict(
            assay=assay,
            kind=kind,
            weights=cal["weights"][key] if kind == "copula" else cal[key],
            offsets=cal["offsets"] if kind == "copula" else offsets(h),
        )
        (pack / "model.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
        shutil.copy2(source / "history.npz", pack / "history.npz")
        n = len(q["X"])
        # Use the same frozen calibration for the full input, then disable individual or lineage information.
        query = np.concatenate(
            [
                q["X"],
                q["X"],
                np.broadcast_to(np.nanmedian(h["X"], axis=0), q["X"].shape),
            ]
        )
        tissues = np.concatenate(
            [q["tissues"], np.full(n, "unrepresented-lineage"), q["tissues"]]
        )
        replay = model(pack, query, tissues)
        expected = predictions[key]
        np.testing.assert_allclose(replay[:n], expected, atol=3e-6, rtol=0)
        np.savez_compressed(
            source / "inference_ablation.npz",
            patients=q["patients"],
            targets=h["targets"],
            matched=replay[:n],
            no_tissue=replay[n : 2 * n],
            no_pilot=replay[2 * n :],
        )
        with (pack / "example.tsv").open("w", newline="") as ex:
            w = csv.writer(ex, delimiter="\t")
            w.writerow(["sample_id", "tissue", *h["pilots"]])
            i = np.flatnonzero(np.isfinite(q["X"]).sum(axis=1) >= 12)[0]
            w.writerow([q["patients"][i], q["tissues"][i], *q["X"][i]])
        validation = dict(
            rows=n,
            outputs=len(h["targets"]),
            predictions=n * len(h["targets"]),
            max_abs=float(abs(replay[:n] - expected).max()),
        )
    (pack / "vhcell").mkdir(exist_ok=True)
    (pack / "vhcell/__init__.py").write_text("")
    shutil.copy2(src.parent / "src/vhcell/landmark_transfer.py", pack / "vhcell")
    for f in (
        "superiority_drug_predict",
        "superiority_drug_copula",
        "superiority_drug_positive",
        "superiority_drug",
        "multitask_drug",
    ):
        shutil.copy2(src / (f + ".py"), pack)
    (pack / "README.md").write_text(
        "# Drug response from a 16-drug pilot\n\nUse the exact original pilot measurement units in this release. "
        + (
            "Inputs are primary PRISM replicate-collapsed log-fold changes for the labeled HTS treatments. "
            if assay == "primary"
            else "Inputs are expanded CTRPv2.0 post-QC concentration-curve areas for the fixed 16 Broad master compound IDs. "
        )
        + "Outputs use the receiving "
        + ("GDSC2" if assay == "gdsc2" else "PRISM secondary-screen")
        + " area-under-the-curve units. Supply the published Oncotree tissue label if known. "
        + "Pilot names and units determine whether a new sample is comparable.\n\n"
        + "With Python 3, NumPy, pandas, SciPy and scikit-learn, run \x60python superiority_drug_predict.py predict . example.tsv estimates.tsv\x60. "
        + "The compact model retains its original training measurements and fixed mixture weights. It regenerates the deterministic regressions and tree fits during inference.\n"
    )
    tar = source / ("superiority_" + assay + "_predictor.tar.gz")
    with tarfile.open(tar, "w:gz") as archive:
        for path in sorted(pack.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.add(path, arcname=path.relative_to(pack))
    validation.update(bytes=tar.stat().st_size, sha256=checksum(tar))
    (source / "portable_replay.json").write_text(
        json.dumps(validation, indent=2) + "\n"
    )
    print(assay, validation, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("export")
    a.add_argument("folder", type=Path)
    a.add_argument("assay", choices=("gdsc2", "prism", "primary"))
    a = sub.add_parser("predict")
    a.add_argument("folder", type=Path)
    a.add_argument("input", type=Path)
    a.add_argument("output", type=Path)
    opt = p.parse_args()
    if opt.action == "export":
        export(opt.folder, opt.assay)
    else:
        ids, x, t = read_tsv(opt.folder, opt.input)
        pred = model(opt.folder, x, t)
        with (
            np.load(opt.folder / "history.npz") as h,
            opt.output.open("w", newline="") as dest,
        ):
            w = csv.writer(dest, delimiter="\t")
            w.writerow(["sample_id", *h["targets"]])
            w.writerows([i, *v] for i, v in zip(ids, pred))
