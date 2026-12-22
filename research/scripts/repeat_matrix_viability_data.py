"""Register Sanger/Helsinki physical matrices and project only permitted screen measurements."""

import argparse
import hashlib
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd

from repeat_matrix_helsinki_metadata import NS, design_rows, token

NEIGHBORS = [f"neighbor{i}" for i in range(8)]
DOSES = [f"{axis}{i}" for axis in "ab" for i in range(3)]
MONOS = [f"mono_{k}" for k in DOSES]
SKEY = [
    "PROJECT_NAME",
    "BARCODE",
    "MASTER_CELL_ID",
    "cmatrix",
    "lib1_drug_id",
    "lib2_drug_id",
]
SMETA = [*SKEY, "CELL_LINE_NAME", "POSITION", "lib1_conc", "lib2_conc", "treatment"]
SITES = ("Sanger", "Helsinki")


def hashed(s):
    return hashlib.sha256(s.encode()).hexdigest()


def allocate(rows, cal_limit=1024, test_limit=512):
    by_pair = sorted(rows.pair.unique(), key=lambda p: hashed("matrix-f15-cal-v1/" + p))
    cal = set(by_pair[::4])
    rows = rows.assign(
        anchor=rows.pair.isin(cal),
        order=rows.id.map(lambda i: hashed("matrix-f15-matrix-v1/" + i)),
    )
    rows = rows.sort_values(["pair", "order", "id"])
    rows["round"] = rows.groupby("pair").cumcount()
    rows = rows.sort_values(["round", "order", "id"])
    out = (
        pd.concat(
            [rows[rows.anchor].head(cal_limit), rows[~rows.anchor].head(test_limit)]
        )
        .drop(columns=["round", "order"])
        .reset_index(drop=True)
    )
    if out.id.duplicated().any():
        raise ValueError("Nonunique selected physical matrix")
    return out


def choose_grid(coords):
    ax = [sorted({c[j] for c in coords if c[j] > 0}) for j in (0, 1)]
    if not all(len(a) == 7 for a in ax) or not all(
        (a, b) in coords for a in ax[0] for b in ax[1]
    ):
        raise ValueError("Expected complete seven-dose cross")
    first, second = (v[2:5] for v in ax)
    cells = [coords[a, b] for a in first for b in second]
    return {
        **dict(zip(NEIGHBORS, cells[:4] + cells[5:])),
        **dict(zip(DOSES, [*first, *second])),
        "center_row": cells[4],
    }


def compound_keys(folder):
    pub = json.loads((folder / "pubchem_ids.json").read_text())
    out = {}
    for name, r in pub.items():
        ids = {
            v["InChIKey"].split("-")[0]
            for v in r.get("properties", [])
            if v.get("InChIKey")
        }
        out[token(name)] = next(iter(ids)) if len(ids) == 1 else "name-" + token(name)
    return out


def pair_tag(a, b, compounds):
    return "/".join(sorted([compounds[token(a)], compounds[token(b)]]))


def helsinki_roster(folder):
    compounds = compound_keys(folder)
    records = []
    for f in sorted(folder.glob("*.xlsx")):
        frame = pd.DataFrame.from_records(design_rows(f))
        for (pair, cell, a, b), g in frame.groupby(
            ["PairIndex", "Cell", "Drug1", "Drug2"], sort=False
        ):
            coords = {
                (float(x), float(y)): int(i)
                for x, y, i in g[["Conc1", "Conc2", "row"]].itertuples(
                    index=False, name=None
                )
            }
            if len(coords) != len(g):
                raise ValueError("Duplicate physical well")
            grid = choose_grid(coords)
            for k in DOSES:
                d = grid[k]
                grid["mono_" + k] = coords[(d, 0) if k[0] == "a" else (0, d)]
            role = (
                "DECREASE development"
                if f.name.startswith("192_")
                else "DECREASE validation"
            )
            if set(g.ConcUnit) != {"nM"}:
                raise ValueError("Helsinki unit mismatch")
            records.append(
                {
                    **grid,
                    "id": f"Helsinki/{f.name}/{pair}/{cell}/{a}/{b}",
                    "pair": pair_tag(a, b, compounds),
                    "line": cell,
                    "experiment": f.name,
                    "plate": "",
                    "first": a,
                    "second": b,
                    "source": f.name,
                    "raw_unit": "nM",
                    "control_row": coords[0, 0],
                    "published_role": role,
                }
            )
    return allocate(pd.DataFrame(records))


def physical_id(keys):
    return "Sanger/" + "/".join(map(str, keys))


def sanger_tables(source):
    with zipfile.ZipFile(source) as book:
        for name in sorted(n for n in book.namelist() if n.endswith(".csv")):
            with book.open(name) as stream:
                raw = pd.read_csv(stream, usecols=SMETA)
            raw["record"] = raw.index
            keep = raw.treatment.eq("C") & raw.lib1_conc.gt(0) & raw.lib2_conc.gt(0)
            yield name, raw.loc[keep]


def sanger_roster(source, folder):
    compounds = compound_keys(folder)
    annotations = {}
    for f in sorted((folder / "sanger_annotation").glob("*.csv")):
        cols = ["lib1_ID", "lib1_name", "lib2_ID", "lib2_name"]
        for a, na, b, nb in (
            pd.read_csv(f, usecols=cols)[cols]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        ):
            for i, n in ((a, na), (b, nb)):
                if annotations.setdefault(i, n) != n:
                    raise ValueError("Sanger drug ID name mismatch")
    candidates = []
    for name, raw in sanger_tables(source):
        u = raw.drop_duplicates(SKEY + ["lib1_conc", "lib2_conc"])
        obs = u.groupby(SKEY).agg(
            a=("lib1_conc", "nunique"),
            b=("lib2_conc", "nunique"),
            n=("POSITION", "size"),
            coords=("POSITION", "nunique"),
            line=("CELL_LINE_NAME", "first"),
        )
        counts = raw.groupby(SKEY).size()
        complete = obs[
            obs.a.eq(7) & obs.b.eq(7) & obs.n.eq(49) & obs.coords.eq(49) & counts.eq(49)
        ].reset_index()
        for row in complete.itertuples(index=False, name=None):
            keys = row[:6]
            project, plate, _, _, a, b = keys
            first, second = annotations[a], annotations[b]
            candidates.append(
                {
                    "id": physical_id(keys),
                    "pair": pair_tag(first, second, compounds),
                    "line": row[-1],
                    "experiment": project,
                    "plate": f"{project}/{plate}",
                    "first": first,
                    "second": second,
                    "source": name,
                    "raw_unit": "uM",
                    "published_role": "Sanger panel",
                    **dict(zip(SKEY, keys)),
                }
            )
    cohort = allocate(pd.DataFrame(candidates))
    registered = []
    for name, raw in sanger_tables(source):
        selected = cohort.loc[cohort.source.eq(name), SKEY]
        if selected.empty:
            continue
        matched = raw.merge(selected, on=SKEY, validate="many_to_one")
        for keys, g in matched.groupby(SKEY, sort=False):
            coords = {
                (a, b): i
                for a, b, i in g[["lib1_conc", "lib2_conc", "record"]].itertuples(
                    index=False, name=None
                )
            }
            grid = choose_grid(coords)
            for axis, indices in (("a", (0, 3, 5)), ("b", (0, 1, 2))):
                for i, j in enumerate(indices):
                    grid[f"mono_{axis}{i}"] = grid[f"neighbor{j}"]
            registered.append({"id": physical_id(keys), **grid})
    return cohort.merge(pd.DataFrame(registered), on="id", validate="one_to_one")


def write_immutable(path, payload):
    signature = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != signature:
        raise ValueError(f"{path.name} already frozen with different contents")
    if not path.exists():
        path.write_text(signature)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def register(matrix, dest, site):
    source = matrix / "sanger_metadata/matrix_well_stats_GDSC_007_010_plus_Spiper1.zip"
    folder = matrix / "external_metadata/helsinki"
    roster = (
        helsinki_roster(folder) if site == "Helsinki" else sanger_roster(source, folder)
    )
    out = dest / f"{site}_roster.csv.gz"
    if out.exists():
        raise FileExistsError(out)
    if any(
        set(g.loc[~g.anchor, "center_row"]) & set(g[NEIGHBORS].to_numpy().ravel())
        for _, g in roster.groupby("source")
    ):
        raise ValueError("A held center is a neighbor")
    roster.to_csv(out, index=False, compression={"method": "gzip", "mtime": 0})
    sources = (
        [folder / p for p in roster.source.unique()] if site == "Helsinki" else [source]
    )
    write_immutable(
        dest / f"{site}_registry.json",
        {
            "site": site,
            "matrices": len(roster),
            "calibration": int(roster.anchor.sum()),
            "held": int((~roster.anchor).sum()),
            "pairs": roster.pair.nunique(),
            "cells": roster.line.nunique(),
            "physical_plate_count": (
                roster.plate.nunique() if site == "Sanger" else None
            ),
            "workbook_or_project": roster.experiment.value_counts().to_dict(),
            "source_sha256": {p.name: digest(p) for p in sources},
            "roster_sha256": digest(out),
            "canonical_keys": "Unique PubChem structural connectivity; declared name key when unresolved",
            "held_center_responses_read": 0,
        },
    )


def helsinki_observed(path, allowed):
    vals = {}
    with zipfile.ZipFile(path) as book, book.open("xl/worksheets/sheet1.xml") as stream:
        strs = [
            "".join(n.itertext())
            for n in ET.fromstring(book.read("xl/sharedStrings.xml"))
        ]
        field = None
        for _, row in ET.iterparse(stream, events=("end",)):
            if row.tag != NS + "row":
                continue
            i = int(row.attrib["r"])
            if i == 1:
                field = next(
                    re.match("[A-Z]+", c.get("r")).group()
                    for c in row
                    if c.get("t") == "s"
                    and strs[int(c.findtext(NS + "v"))] == "Response"
                )
            elif i in allowed:
                val = next(c for c in row if c.get("r") == f"{field}{i}").findtext(
                    NS + "v"
                )
                vals[i] = float(val) if val is not None else np.nan
            row.clear()
    if set(vals) != allowed:
        raise ValueError("Helsinki source rows missing")
    return vals


def sanger_observed(stream, allowed):
    # Filter source rows before asking pandas to parse the response fields.
    permitted = sorted(allowed)
    wanted = set(permitted)
    cols = ["lib1_y", "lib2_y", "inhibition"]
    frame = pd.read_csv(
        stream,
        usecols=cols,
        skiprows=lambda lineno: bool(lineno) and lineno - 1 not in wanted,
    )
    if len(frame) != len(permitted):
        raise ValueError("Sanger source rows missing")
    return frame[cols].set_axis(permitted)


def project(matrix, dest, site, truth=False):
    if truth:
        # Validate both sites' issued banks before projecting either receiving outcome.
        from repeat_matrix_viability_score import seal

        gate = dest / "release.json"
        if not gate.is_file():
            raise ValueError(
                "Both receiving-site prediction banks must be released before reading held wells"
            )
        if not json.loads(gate.read_text()):
            raise ValueError("Empty receiving-site release receipt")
        seal(dest)
    rp = dest / f"{site}_roster.csv.gz"
    lock = json.loads((dest / f"{site}_registry.json").read_text())
    if digest(rp) != lock["roster_sha256"]:
        raise ValueError("Physical registry changed")
    roster = pd.read_csv(rp, keep_default_na=False)
    if truth:
        roster = roster[~roster.anchor].reset_index(drop=True)
    x = np.full((len(roster), 20), np.nan)
    y = np.full(len(roster), np.nan)
    source = matrix / "sanger_metadata/matrix_well_stats_GDSC_007_010_plus_Spiper1.zip"
    folder = matrix / "external_metadata/helsinki"
    references = {}
    spreads = []
    for name, local in roster.groupby("source", sort=False):
        if truth:
            allowed = set(local.center_row)
        else:
            allowed = (
                set(local[NEIGHBORS].to_numpy().ravel())
                | set(local.loc[local.anchor, "center_row"])
                | set(local[MONOS].to_numpy().ravel())
            )
            if site == "Helsinki":
                allowed.update(local.control_row)
            if set(local.loc[~local.anchor, "center_row"]) & allowed:
                raise ValueError("Sealed center in input projection")
        if site == "Helsinki":
            vals = helsinki_observed(folder / name, allowed)
            convert = (
                (lambda v: v) if name.startswith("192_") else (lambda v: 100.0 - v)
            )
            if not truth:
                controls = [vals[v] for v in local.control_row]
                references[name] = [
                    float(v) for v in np.quantile(controls, [0, 0.5, 1])
                ]
            for row in local.itertuples():
                ix = row.Index
                if row.anchor or truth:
                    y[ix] = convert(vals[row.center_row])
                if not truth:
                    x[ix, :14] = [
                        convert(vals[getattr(row, k)]) for k in NEIGHBORS + MONOS
                    ]
                    x[ix, 14:] = np.array([getattr(row, k) for k in DOSES]) / 1000
        else:
            with zipfile.ZipFile(source) as z, z.open(name) as stream:
                vals = sanger_observed(stream, allowed)
            for row in local.itertuples():
                ix = row.Index
                if row.anchor or truth:
                    y[ix] = 100 * (1 - vals.at[row.center_row, "inhibition"])
                if not truth:
                    raw = vals.loc[[getattr(row, k) for k in NEIGHBORS]]
                    x[ix, :8] = 100 * (1 - raw.inhibition.to_numpy())
                    for j, (k, inds) in enumerate(
                        [
                            ("lib1_y", [0, 1, 2]),
                            ("lib1_y", [3, 4]),
                            ("lib1_y", [5, 6, 7]),
                            ("lib2_y", [0, 3, 5]),
                            ("lib2_y", [1, 6]),
                            ("lib2_y", [2, 4, 7]),
                        ]
                    ):
                        mono = raw[k].iloc[inds].to_numpy()
                        finite = mono[np.isfinite(mono)]
                        x[ix, 8 + j] = (
                            100 * (1 - np.median(finite)) if len(finite) else np.nan
                        )
                        if len(finite):
                            spreads.append(float(np.ptp(finite)))
                    x[ix, 14:] = [getattr(row, k) for k in DOSES]
    out = dest / f"{site}_{'truth' if truth else 'inputs'}.npz"
    if out.exists():
        raise FileExistsError(out)
    payload = {"ids": roster.id.to_numpy(str), "y": y}
    if not truth:
        payload.update(
            x=x,
            anchor=roster.anchor.to_numpy(bool),
            **{
                k: roster[k].to_numpy(str)
                for k in ("pair", "line", "experiment", "plate", "published_role")
            },
        )
    np.savez_compressed(out, **payload)
    write_immutable(
        dest / f"{site}_{'truth' if truth else 'masked'}_receipt.json",
        {
            "registered": len(roster),
            "finite_centers": int(np.isfinite(y).sum()),
            "finite_features": int(np.isfinite(x).all(1).sum()) if not truth else None,
            "held_centers_projected": int(len(roster)) if truth else 0,
            "assay_control_range_by_workbook": references,
            "maximum_difference_repeated_single_agent_values": max(
                spreads, default=None
            ),
            "sha256": digest(out),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=["register", "masked", "truth"])
    cli.add_argument("matrix", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("site", choices=SITES)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.task == "register":
        register(args.matrix, args.out, args.site)
    else:
        project(args.matrix, args.out, args.site, truth=args.task == "truth")
