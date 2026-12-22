"""Audit the sealed F23 Vanderbilt field across the source's original kinase pathway groups."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def catalogue(source):
    import xlrd

    path = next((source / "Burnette/source_metadata").glob("*MOESM2*.xls"))
    sheet = xlrd.open_workbook(path, on_demand=True).sheet_by_index(0)
    header = sheet.row_values(0)
    records = []
    for i in range(1, sheet.nrows):
        values = sheet.row_values(i)
        records.append(
            dict(
                zip(
                    (
                        "compound_id",
                        "catalogue",
                        "drug",
                        "original_target",
                        "original_pathway",
                    ),
                    [
                        int(values[header.index("Drug #")]),
                        *[
                            str(values[header.index(k)]).strip()
                            for k in (
                                "Catalog Number",
                                "Product Name",
                                "Target",
                                "Pathway",
                            )
                        ],
                    ],
                    strict=True,
                )
            )
        )
    return sorted(records, key=lambda r: r["compound_id"])


def roster(stage):
    records = catalogue(stage)
    by_id = {r["compound_id"]: r for r in records}
    if len(records) != 429 or len(by_id) != 429:
        raise ValueError("Incomplete original pharmacology catalog")
    field = read(stage / "early_physical.csv")
    tested = []
    for r in field:
        if r["site"] != "Vanderbilt-Burnette" or r["role"] != "primary":
            continue
        info = by_id[int(r["compound_id"])]
        if (
            info["drug"] != r["drug"].strip()
            or info["catalogue"] != r["condition"].strip()
        ):
            raise ValueError("Drug label mismatch")
        tested.append({"group_id": r["group_id"], **info})
    if len(tested) != 784:
        raise ValueError("Incomplete primary mapping")
    dest = stage / "Burnette_pathway_roster.csv"
    with dest.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(tested[0]))
        w.writeheader()
        w.writerows(tested)
    return {
        k: dict(Counter(r[k] for r in records))
        for k in ("original_pathway", "original_target")
    }


def blocked(losses, labels, names, nominee, seed=18220, draws=50000):
    classes = np.unique(labels)
    ix = names.index(nominee)
    others = np.array([i for i in range(len(names)) if i != ix])
    sizes = np.array([(labels == label).sum() for label in classes])
    totals = np.array([losses[labels == k].sum(0) for k in classes])

    def point(weights):
        means = weights @ totals / (weights @ sizes)
        j = others[np.argmin(means[others])]
        return {
            "nominee_mae": float(means[ix]),
            "best": names[j],
            "best_mae": float(means[j]),
            "gain": float(means[j] - means[ix]),
        }

    w = np.ones(len(classes))
    full = point(w)
    leave_out = {}
    for i, k in enumerate(classes):
        weights = w.copy()
        weights[i] = 0
        leave_out[str(k)] = point(weights)
    rng = np.random.default_rng(seed)
    gains = []
    for offset in range(0, draws, 1024):
        b = rng.multinomial(
            len(classes),
            np.full(len(classes), 1 / len(classes)),
            size=min(1024, draws - offset),
        )
        mae = b @ totals / (b @ sizes)[:, None]
        gains.extend(mae[:, others].min(axis=1) - mae[:, ix])
    return {
        "draws": draws,
        "unit": "whole original pathway cluster, compounds retain equal weight",
        "pathway_sizes": dict(zip(map(str, classes), map(int, sizes), strict=True)),
        "full": full,
        "ci95": np.quantile(gains, [0.025, 0.975]).tolist(),
        "leave_pathway_out": leave_out,
    }


def complete_on_site(bank_ids, names, values, ordered, primary):
    if len(set(bank_ids)) != len(bank_ids) or set(bank_ids) != set(ordered):
        raise ValueError("Partial bank has a different physical group roster")
    indices = {k: i for i, k in enumerate(bank_ids)}
    aligned = values[:, [indices[k] for k in ordered]]
    required = [i for i, k in enumerate(ordered) if k in primary]
    if len(required) != len(primary) or not required:
        raise ValueError("Invalid primary group roster")
    keep = np.isfinite(aligned[:, required]).all(axis=1)
    return [
        method for method, valid in zip(names, keep, strict=True) if valid
    ], aligned[keep]


def review(stage, fit, native_on_site=False):
    released = json.loads((stage / "f23_physical_release.json").read_text())
    path = stage / "late_nuclear_counts.csv"
    m = fit / "f23_joint_numeric_seal.json"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != released["late_physical_sha256"]
        or hashlib.sha256(m.read_bytes()).hexdigest()
        != released["joint_forecast_sha256"]
    ):
        raise ValueError("Unbound physical outcomes")
    seal = json.loads(m.read_text())
    bank_path = fit / seal["forecast"]
    if (
        hashlib.sha256(bank_path.read_bytes()).hexdigest()
        != seal["files"][seal["forecast"]]
    ):
        raise ValueError("Unbound forecasts")
    roster_path = stage / "Burnette_pathway_roster.csv"
    roster_rows = read(roster_path)
    points = {r["group_id"]: r for r in read(stage / "target_groups.csv")}
    actual = {
        r["group_id"]: r
        for r in read(path)
        if r["site"] == "Vanderbilt-Burnette" and r["role"] == "primary"
    }
    labels = {}
    errors = defaultdict(list)
    with np.load(bank_path, allow_pickle=False) as b:
        names = b["names"].tolist()
        ids = {g: i for i, g in enumerate(b["group_id"].tolist())}
        values = b["values"]
        if native_on_site:
            partial = fit / seal["partial_forecast"]
            if (
                hashlib.sha256(partial.read_bytes()).hexdigest()
                != seal["files"][seal["partial_forecast"]]
            ):
                raise ValueError("Partial native bank is unbound")
            with np.load(partial) as q:
                included, projected = complete_on_site(
                    q["group_id"].tolist(),
                    q["names"].tolist(),
                    q["values"],
                    b["group_id"].tolist(),
                    set(actual),
                )
            if set(included) & set(names):
                raise ValueError("Duplicate native method")
            names.extend(included)
            values = np.vstack((values, projected))
        for r in roster_rows:
            gid = r["group_id"]
            drug = r["compound_id"]
            if actual[gid]["eligible"] != "1" or not actual[gid]["count72"]:
                continue
            y = np.log2(
                (float(actual[gid]["count72"]) + 1)
                / (float(points[gid]["count48"]) + 1)
            )
            errors[drug].append(abs(values[:, ids[gid]] - y))
            labels[drug] = r["original_pathway"]
    drugs = sorted(errors)
    out = blocked(
        np.stack([np.mean(errors[d], axis=0) for d in drugs]),
        np.array([labels[d] for d in drugs]),
        names,
        seal["nominee"],
    )
    out.update(
        {
            "compound_count": len(drugs),
            "source_groups": sum(map(len, errors.values())),
            "methods": len(names),
            "nominee": seal["nominee"],
            "registry_sha256": hashlib.sha256(roster_path.read_bytes()).hexdigest(),
        }
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("--released-fit", type=Path)
    p.add_argument("--native-on-site", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            review(a.stage, a.released_fit, a.native_on_site)
            if a.released_fit
            else roster(a.stage),
            indent=2,
            sort_keys=True,
        )
    )
