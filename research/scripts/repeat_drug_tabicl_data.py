"""Prepare label-masked drug experiments and a donor-disjoint prospective reserve."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_drug_data import digest, write_json
from repeat_drug_dose import interpolation, normalize, sigmoid_states
from repeat_drug_dose_data import five_indices

PANELS = ("dose_replication", "dose_expansion", "dose_new_labs")
OUTER = [0, 1, 3, 4]


def allocate(eligible, used):
    def key(*labels):
        return hashlib.sha256(
            "/".join(("tabicl-drug-reserve-v1", *labels)).encode()
        ).digest()

    assigned, balance = {}, Counter()
    for family in sorted(
        eligible.keys() - used, key=lambda x: (len(eligible[x]), key(x))
    ):
        site = min(eligible[family], key=lambda s: (balance[s], key(family, s)))
        assigned[family] = site
        balance[site] += 1
    for family, sites in eligible.items():
        if family not in assigned:
            assigned[family] = min(sites, key=lambda s: key(family, s))
    return assigned


def authorized_measurements(path, allowed):
    """Use identity/dose as a gate before parsing a response value."""
    values = {}
    with gzip.open(path, "rt") as stream:
        for row in csv.DictReader(stream):
            key = row["family"], row["drug"], float(row["dose"])
            if key in allowed:
                if key in values:
                    raise ValueError(f"Duplicate physical dose aggregate {key}")
                values[key] = float(row["viability"])
    if values.keys() != allowed or not np.isfinite(list(values.values())).all():
        raise ValueError("Missing or nonfinite allowed measurement")
    return values


def encode(d):
    tr = d["training"]
    y = d["target_train"]
    conc = d["concentrations_log10"]
    obs = d["neighbors"]
    if (
        tr.dtype.kind != "b"
        or not np.isfinite(y[tr]).all()
        or not np.isnan(y[~tr]).all()
    ):
        raise ValueError("Expected finite calibration and fully masked held labels")
    if set(d["family"][tr]) & set(d["family"][~tr]):
        raise ValueError("Donor appears in both calibration and query")
    if not (
        np.isfinite(conc).all() and np.isfinite(obs).all() and (np.diff(conc) > 0).all()
    ):
        raise ValueError("Invalid observed curve")
    rel = (conc - conc[:, :1]) / (conc[:, -1:] - conc[:, :1])
    linear = interpolation(rel, obs)
    hill = np.empty(len(y))
    # Chunk the chemistry-only calculation so its large curve-shape grid is transient.
    for start in range(0, len(y), 512):
        take = slice(start, start + 512)
        state, likelihood = sigmoid_states(rel[take], obs[take], 0.1)
        hill[take] = (state * normalize(likelihood)).sum(1)
    matrix = [conc, obs, linear[:, None], hill[:, None]]
    features = (
        [f"log_dose_{i}" for i in range(1, 6)]
        + [f"viability_{i}" for i in (1, 2, 4, 5)]
        + ["interpolation", "hill_mean"]
    )
    for col in ("site", "drug"):
        levels = np.unique(d[col][tr])
        if set(d[col][~tr]) - set(levels):
            raise ValueError(f"Query contains uncalibrated {col}")
        matrix.append(d[col][:, None] == levels)
        features.extend(f"{col}_{v}" for v in levels)
    x = np.column_stack(matrix).astype("f4")
    return {
        "train_X": x[tr],
        "train_y": y[tr],
        "test_X": x[~tr],
        "features": np.array(features),
        "train_hill": hill[tr],
        "test_hill": hill[~tr],
        "train_linear": linear[tr],
        "test_linear": linear[~tr],
    }


def prepare(root):
    out = root / "tabicl"
    if not (out / "frozen_plan.md").is_file():
        raise ValueError("Freeze the prospective plan first")
    previous, calibrated, by_site = set(), set(), defaultdict(set)
    inputs, source_hashes = {}, {}
    for panel in ("dose", *PANELS):
        source = root / panel
        seal = json.loads((source / "seal.json").read_text())
        path = source / "inputs.npz"
        if digest(path) != seal["inputs.npz"]:
            raise ValueError(f"Changed archived predictor inputs: {panel}")
        source_hashes[panel + "/inputs.npz"] = seal["inputs.npz"]
        with np.load(path, allow_pickle=False) as archive:
            d = dict(archive)
        previous.update(d["family"])
        calibrated.update(d["family"][d["training"]])
        for site in np.unique(d["site"]):
            by_site[site].update(d["family"][d["site"] == site])
        if panel in PANELS:
            inputs[panel] = d
    eligible, grids = defaultdict(set), {}
    for panel, d in inputs.items():
        seal = json.loads((root / panel / "seal.json").read_text())
        for site in np.unique(d["site"]):
            path = root / panel / f"{site}_measured.csv.gz"
            if digest(path) != seal[path.name]:
                raise ValueError("Measured archive digest changed")
            source_hashes[panel + "/" + path.name] = seal[path.name]
            roster = set(d["drug"][(d["site"] == site) & ~d["training"]])
            ignore = calibrated | by_site[site]
            frames = pd.read_csv(
                path, usecols=["family", "drug", "dose"], float_precision="round_trip"
            )
            frames = frames[frames.drug.isin(roster) & ~frames.family.isin(ignore)]
            grid = {}
            for (family, drug), rows in frames.groupby(["family", "drug"]):
                doses = rows.dose.to_numpy()
                ix = five_indices(doses)
                if ix is not None:
                    grid[(family, drug)] = doses[ix]
                    eligible[family].add(site)
            grids[panel, site] = grid
    assigned = allocate(eligible, previous)
    rows_by_panel = {}
    summary = defaultdict(list)
    for panel, d in inputs.items():
        dest = out / panel
        dest.mkdir(exist_ok=True)
        reserve = []
        for site in np.unique(d["site"]):
            reserve.extend(
                (site, f, k, conc)
                for (f, k), conc in grids[panel, site].items()
                if assigned[f] == site
            )
        roster = [
            {
                "site": s,
                "family": f,
                "drug": k,
                "center": float(c[2]),
                "strictly_new": f not in previous,
            }
            for s, f, k, c in reserve
        ]
        write_json(dest / "reserve_roster.json", roster)
        rows_by_panel[panel] = reserve
        for row in roster:
            summary[row["site"]].append(row)
    # All keys are now frozen using only metadata, before opening new response fields.
    rosters = {p: digest(out / p / "reserve_roster.json") for p in PANELS}
    write_json(
        out / "roster_seal.json",
        {
            "plan": digest(out / "frozen_plan.md"),
            "source": source_hashes,
            "rosters": rosters,
        },
    )
    for panel, d in inputs.items():
        dest = out / panel
        reserve = rows_by_panel[panel]
        values = {}
        for site in np.unique(d["site"]):
            allowed = {
                (f, k, float(v))
                for s, f, k, c in reserve
                if s == site
                for v in c[OUTER]
            }
            for row, value in authorized_measurements(
                root / panel / f"{site}_measured.csv.gz", allowed
            ).items():
                values[(site, *row)] = value
        sites, families, drugs, doses = map(np.asarray, zip(*reserve))
        probes = np.array(
            [[values[s, f, k, float(v)] for v in c[OUTER]] for s, f, k, c in reserve]
        )
        extra = {
            "site": sites,
            "family": families,
            "drug": drugs,
            "training": np.zeros(len(sites), bool),
            "concentrations_log10": np.log10(doses),
            "neighbors": probes,
            "target_train": np.full(len(sites), np.nan),
        }
        all_curves = {k: np.concatenate([v, extra[k]]) for k, v in d.items()}
        np.savez_compressed(dest / "inputs.npz", **encode(all_curves))
        q = ~all_curves["training"]
        historical = np.arange(q.sum()) < (~d["training"]).sum()
        np.savez_compressed(
            dest / "queries.npz",
            site=all_curves["site"][q],
            family=all_curves["family"][q],
            drug=all_curves["drug"][q],
            historical=historical,
            strictly_new=np.array([f not in previous for f in all_curves["family"][q]]),
        )
        # Refit the exact archived conventional models using the same calibration labels.
        conventional = {
            k: np.concatenate([v[d["training"]], extra[k]]) for k, v in d.items()
        }
        np.savez_compressed(dest / "conventional_inputs.npz", **conventional)
        write_json(
            dest / "inputs.sha256.json",
            {
                name: digest(dest / name)
                for name in (
                    "inputs.npz",
                    "queries.npz",
                    "conventional_inputs.npz",
                    "reserve_roster.json",
                )
            },
        )
    overview = {
        s: {
            "families": len({x["family"] for x in rows}),
            "curves": len(rows),
            "strict_families": len({x["family"] for x in rows if x["strictly_new"]}),
            "strict_curves": sum(x["strictly_new"] for x in rows),
        }
        for s, rows in summary.items()
    }
    write_json(out / "reserve_counts.json", overview)
    print(overview)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    prepare(p.parse_args().root)
