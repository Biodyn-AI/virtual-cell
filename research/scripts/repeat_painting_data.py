"""Generate held compound profiles while isolating vehicle/anchor measurements."""

import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from repeat_painting_fetch import FEATURES

SITES = (2, 3, 9, 10, 5, 6)
VEHICLE = "JCP2022_033924"


def role(ident):
    return (
        int.from_bytes(
            hashlib.sha256(("jump-shape-replication-v1/" + ident).encode()).digest(),
            "big",
        )
        % 3
        == 0
    )


def layout(well):
    positions = []
    for name in well:
        match = re.fullmatch(r"([A-Z]+)([0-9]+)", name)
        if not match:
            raise ValueError(f"Unrecognized plate coordinate {name}")
        row = 0
        for char in match.group(1):
            row = row * 26 + ord(char) - 64
        positions.append((row - 1, int(match.group(2)) - 1))
    positions = np.array(positions, float)
    return 2 * positions / positions.max(0) - 1


def normalize(values, coords, vehicle, scale_floor=None):
    # Vehicle wells alone define spatial bias and feature units.
    base = np.nanmedian(values[vehicle], axis=0)
    mad = np.nanmedian(abs(values[vehicle] - base), axis=0) * 1.4826
    sd = np.nanstd(values[vehicle], axis=0)
    scale = np.maximum.reduce([mad, sd * 0.2, 1e-8 * np.maximum(1, abs(base))])
    if scale_floor is not None:
        scale = np.maximum(scale, scale_floor)
    values = (values - base) / scale
    x, y = coords.T
    z = np.stack([x, y, x * y, x * x, y * y], axis=1)
    z -= z[vehicle].mean(axis=0)
    c = np.nan_to_num(np.clip(values[vehicle], -3, 3))
    fitted = np.linalg.solve(
        z[vehicle].T @ z[vehicle] + 4 * np.eye(z.shape[1]), z[vehicle].T @ c
    )
    return values - z @ fitted


def prepare(root, stage, sites=SITES, hold=(5, 6), finite=False):
    if stage == "truth" and not (root / "seal.json").exists():
        raise ValueError("Seal required before reading treated target rows")
    source = root / "source" if (root / "source").is_dir() else root.parent / "source"
    meta = pd.read_csv(source / "well.csv.gz", dtype=str)
    cohorts = []
    records = []
    plate_counts = {}
    proj = []
    for manifest in sorted(source.glob("profiles_*.json")):
        proj.extend(json.loads(manifest.read_text()))
    for s in sites:
        subset = [r for r in proj if r["Metadata_Source"] == f"source_{s}"]
        if not subset:
            raise ValueError(f"No physical batches for site {s}")
        for row in subset:
            plate = row["Metadata_Plate"]
            pid = row["projection"]
            # Only materialize the DMSO and calibration wells at the new sites before freeze.
            ro = meta[
                (meta.Metadata_Source == f"source_{s}") & (meta.Metadata_Plate == plate)
            ].set_index("Metadata_Well")
            if not ro.index.is_unique:
                raise ValueError("Ambiguous well")
            cols = (
                pq.read_table(source / pid, columns=["Metadata_Well"])
                .to_pandas()
                .Metadata_Well.astype(str)
            )
            if not cols.is_unique:
                raise ValueError("Duplicate physical profile")
            roi = ro.reindex(cols).Metadata_JCP2022
            available = set(roi.dropna().unique()) - {VEHICLE}
            cohorts.append(available)
            if stage == "truth" and s not in hold:
                continue
            coords = layout(cols)
            allowed = np.array(
                [
                    isinstance(n, str)
                    and (
                        n == VEHICLE
                        or s not in hold
                        or (role(n) if stage == "inputs" else not role(n))
                    )
                    for n in roi
                ]
            )
            vehicle = (roi == VEHICLE).to_numpy()[allowed]
            if vehicle.sum() < 12:
                raise ValueError(f"Too few vehicle wells {plate}")
            allowed_wells = cols[allowed].tolist()
            sub = (
                pq.read_table(
                    source / pid,
                    columns=["Metadata_Well", *FEATURES],
                    filters=[("Metadata_Well", "in", allowed_wells)],
                )
                .to_pandas()
                .set_index("Metadata_Well")
                .reindex(allowed_wells)
            )
            values = sub[FEATURES].to_numpy(float)
            if finite:
                values = np.where(np.isfinite(values), values, np.nan)
            z = normalize(values, coords[allowed], vehicle)
            sub = pd.DataFrame(z, columns=FEATURES)
            sub["id"] = roi[allowed].to_list()
            sub["coord0"] = coords[allowed, 0]
            sub["coord1"] = coords[allowed, 1]
            sub = sub[sub.id != VEHICLE].groupby("id")[FEATURES].mean()
            design = (
                pd.DataFrame(
                    {
                        "id": roi.to_list(),
                        "coord0": coords[:, 0],
                        "coord1": coords[:, 1],
                    }
                )
                .groupby("id")
                .mean()
            )
            sub = design.join(sub)
            records.append((s, plate, sub))
            plate_counts[plate] = int(vehicle.sum())
    ids = sorted(set.intersection(*cohorts))
    if stage == "truth":
        ids = [n for n in ids if not role(n)]
    save = {
        "ids": np.array(ids),
        "anchor": np.array([role(n) for n in ids]),
        "features": np.array(FEATURES),
    }
    for s in sites:
        site = [(plate, t.reindex(ids)) for sid, plate, t in records if sid == s]
        if not site:
            continue
        save[f"plates{s}"] = np.array([p for p, t in site])
        save[f"profile{s}"] = np.stack([t[FEATURES].values for p, t in site])
        save[f"coords{s}"] = np.stack([t[["coord0", "coord1"]].values for p, t in site])
        if (
            s in hold
            and stage == "inputs"
            and np.isfinite(save[f"profile{s}"][:, ~save["anchor"], :]).any()
        ):
            raise ValueError("A held outcome leaked")
    np.savez_compressed(root / (stage + ".npz"), **save)
    (root / (stage + "_acquisition.json")).write_text(
        json.dumps(
            dict(
                sites=sites,
                held_labs=hold,
                compounds=len(ids),
                controls_per_plate=plate_counts,
            ),
            indent=2,
        )
        + "\n"
    )
    print(stage, len(ids), sum(save["anchor"]), len(records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["inputs", "truth"])
    p.add_argument("folder", type=Path)
    p.add_argument("--held", type=int, nargs=2, default=[5, 6])
    p.add_argument("--finite", action="store_true")
    a = p.parse_args()
    prepare(
        a.folder,
        a.stage,
        sites=(2, 3, 9, 10, *a.held),
        hold=tuple(a.held),
        finite=a.finite,
    )
