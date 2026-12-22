"""Audit original receiving measurements and compare frozen drug forecasts at fixed budgets."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from openpyxl import load_workbook

from multitask_drug import mean_rank


def original_values(reference, study, assay, folder, split):
    q = np.load(folder / (split + ".npz"))
    patients = q["patients"]
    ids = q["assay_ids"]
    columns = q["targets"]
    rowidx = {v: i for i, v in enumerate(ids)}
    colidx = {v: j for j, v in enumerate(columns)}
    totals = np.zeros((len(ids), len(columns)))
    n = np.zeros(totals.shape, dtype=int)
    if assay == "gdsc2":
        w = load_workbook(
            reference / "source/gdsc2.xlsx", read_only=True, data_only=True
        )
        s = w.active
        s.reset_dimensions()
        rows = iter(s.values)
        hdr = next(rows)
        j, k, z = [hdr.index(v) for v in ("SANGER_MODEL_ID", "DRUG_ID", "AUC")]
        for line in rows:
            if (
                line[j] in rowidx
                and line[k] in colidx
                and isinstance(line[z], (float, int))
            ):
                i, c = rowidx[line[j]], colidx[line[k]]
                totals[i, c] += line[z]
                n[i, c] += 1
        w.close()
    else:
        lookup = json.loads((study / "prism_chemicals.json").read_text())
        with (
            study / "source/secondary-screen-dose-response-curve-parameters.csv"
        ).open(newline="") as stream:
            for line in csv.DictReader(stream):
                if (
                    line["passed_str_profiling"].upper() != "TRUE"
                    or line["depmap_id"] not in rowidx
                ):
                    continue
                chem = lookup.get(line["broad_id"])
                if chem not in colidx:
                    continue
                try:
                    value = float(line["auc"])
                except ValueError:
                    continue
                if np.isfinite(value):
                    i, c = rowidx[line["depmap_id"]], colidx[chem]
                    totals[i, c] += value
                    n[i, c] += 1
    actual = np.divide(totals, n, out=np.full(totals.shape, np.nan), where=n > 0)
    truth = np.load(folder / (split + "_truth.npz"))
    np.testing.assert_array_equal(patients, truth["patients"])
    np.testing.assert_array_equal(columns, truth["targets"])
    np.testing.assert_allclose(actual, truth["Y"], rtol=0, atol=2e-14, equal_nan=True)
    return dict(
        cells=len(patients),
        measured_cells=int(np.isfinite(actual).any(axis=1).sum()),
        values=int(np.isfinite(actual).sum()),
        max_abs=float(np.nanmax(abs(actual - truth["Y"]))),
    )


def compare(bank, truth, tissues, candidate):
    valid = np.isfinite(truth).any(axis=1)
    y = truth[valid]
    tissues = tissues[valid]
    keys = list(bank)
    errs = np.stack([np.nanmean(abs(v[valid] - y), axis=1) for v in bank.values()])
    if not np.isfinite(errs).all():
        raise ValueError("Invalid error on eligible outcomes")
    est = errs.mean(axis=1)
    idx = keys.index(candidate)
    comp = np.arange(len(keys)) != idx
    group = np.unique(tissues)
    rng = np.random.default_rng(625)
    draws = rng.integers(len(y), size=(5000, len(y)))
    bootstrap_best = np.full(len(draws), np.inf)
    for i in np.flatnonzero(comp):
        bootstrap_best = np.minimum(bootstrap_best, errs[i][draws].mean(axis=1))
    gain = bootstrap_best - errs[idx][draws].mean(axis=1)
    per_t = np.stack([errs[:, tissues == t].mean(axis=1) for t in group], axis=1)
    tb = per_t[:, rng.integers(len(group), size=(5000, len(group)))].mean(axis=2)
    tg = tb[comp].min(axis=0) - tb[idx]
    best = np.argmin(np.where(comp, est, np.inf))
    return dict(
        candidate=candidate,
        donors=len(y),
        measurements=int(np.isfinite(y).sum()),
        targets=truth.shape[1],
        tissues=len(group),
        best=keys[best],
        candidate_mae=float(est[idx]),
        best_mae=float(est[best]),
        gain=float(est[best] - est[idx]),
        ci95=np.quantile(gain, [0.025, 0.975]).tolist(),
        tissue_equal_gain=float(per_t[comp].mean(axis=1).min() - per_t[idx].mean()),
        tissue_ci95=np.quantile(tg, [0.025, 0.975]).tolist(),
        candidate_rank=mean_rank(bank[candidate][valid], y),
        best_rank=mean_rank(bank[keys[best]][valid], y),
        scores=dict(zip(keys, est.tolist())),
    )


def read_bank(path, patients, targets):
    with np.load(path) as a:
        if not len(set(a["patients"])) == len(a["patients"]):
            raise ValueError("Duplicate patient in forecast bank")
        lookup = {v: i for i, v in enumerate(a["patients"])}
        take = [lookup[i] for i in patients]
        np.testing.assert_array_equal(a["targets"], targets)
        return {
            k: a[k][take].astype(float)
            for k in a.files
            if k not in ("patients", "targets", "weight_json")
        }


def audit_prism(reference, study, split):
    folder = study / "prism"
    q = np.load(folder / (split + ".npz"))
    y = np.load(folder / (split + "_truth.npz"))["Y"]
    ids, targets = q["patients"], q["targets"]
    t = q["tissues"]
    bank = read_bank(folder / (split + "_frozen.npz"), ids, targets)
    bank.update(read_bank(folder / "combined_positive.npz", ids, targets))
    fixed = compare(bank, y, t, "robust_stack")
    fixed["positive"] = compare(bank, y, t, "native_positive")
    comparison = {}
    eligible = np.ones(len(y), bool)
    panels = study / "panel"
    for k in (
        "original",
        "coverage",
        "qr",
        "marginal",
        "supervised_train",
        "supervised_cv",
    ):
        path = (
            folder / "combined_positive.npz"
            if k == "original"
            else panels / k / "combined_positive.npz"
        )
        a = np.load(panels / k / (split + ".npz"))
        np.testing.assert_array_equal(ids, a["patients"])
        eligible &= np.isfinite(a["X"]).sum(axis=1) >= 12
        comparison.update(
            {k + "/" + name: v for name, v in read_bank(path, ids, targets).items()}
        )
    comparison.update(
        {
            "original/" + k: v
            for k, v in bank.items()
            if not k.startswith("scale_") and k != "native_positive"
        }
    )
    panel = compare(
        {k: v[eligible] for k, v in comparison.items()},
        y[eligible],
        t[eligible],
        "supervised_cv/native_positive",
    )
    by_panel = {k: v for k, v in comparison.items() if k.endswith("/native_positive")}
    panel["design_only"] = compare(
        {k: v[eligible] for k, v in by_panel.items()},
        y[eligible],
        t[eligible],
        "supervised_cv/native_positive",
    )
    record = dict(
        original=original_values(reference, study, "prism", folder, split),
        fixed=fixed,
        panels=panel,
    )
    out = study / ("prism_" + split + "_review.json")
    out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(
        split,
        {
            k: (v["donors"], v["candidate_mae"], v["best"], v["best_mae"], v["ci95"])
            for k, v in [("fixed", fixed), ("panels", panel)]
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--assay", choices=("gdsc2", "prism"), default="prism")
    p.add_argument("--partition", default="test")
    a = p.parse_args()
    if a.assay == "prism":
        audit_prism(a.reference, a.study, a.partition)
    else:
        d = original_values(
            a.reference, a.study, "gdsc2", a.study / "gdsc2", a.partition
        )
        (a.study / "gdsc2_replay.json").write_text(json.dumps(d, indent=2) + "\n")
        print(d)
