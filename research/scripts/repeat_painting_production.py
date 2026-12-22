"""Match production library plates by public identifiers, then isolate previously unused responses."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from repeat_painting_fetch import FEATURES, fetch
from repeat_painting_data import role, layout, normalize, VEHICLE

DONORS = (2, 3)
RECEIVERS = (6, 10)
SITES = (*DONORS, *RECEIVERS)


def roster(folder, donors=DONORS, receivers=RECEIVERS, exclude=None):
    source = folder.parent / "source"
    meta = pd.read_csv(source / "well.csv.gz", dtype=str)
    plates = pd.read_csv(source / "plate.csv.gz", dtype=str)
    wells = meta.merge(plates, validate="many_to_one")
    references = set(
        wells[wells.Metadata_PlateType == "TARGET2"].Metadata_JCP2022.dropna()
    ) | {VEHICLE}
    if exclude is not None:
        references.update(json.loads(exclude.read_text())["compounds"])
    production = wells[wells.Metadata_PlateType == "COMPOUND"]
    libraries = {}
    common = None
    for s in (*donors, *receivers):
        sub = production[production.Metadata_Source == f"source_{s}"]
        groups = {
            plate: set(group.Metadata_JCP2022.dropna()) - references
            for plate, group in sub.groupby("Metadata_Plate")
        }
        libraries[s] = groups
        population = set.union(*groups.values())
        common = population if common is None else common & population
    primary = receivers[-1]
    end = libraries[primary]
    selected = {primary: sorted(end, key=lambda p: (-len(end[p] & common), p))[:24]}
    cohort = common & set.union(*(end[p] for p in selected[primary]))
    for s in (*donors, *receivers[:-1]):
        remaining = cohort.copy()
        chosen = []
        for _ in range(36):
            k = min(libraries[s], key=lambda p: (-len(libraries[s][p] & remaining), p))
            if not (libraries[s][k] & remaining):
                break
            chosen.append(k)
            remaining -= libraries[s][k]
        selected[s] = chosen
    ids = sorted(
        set.intersection(
            cohort,
            *(
                set.union(*(libraries[s][p] for p in selected[s]))
                for s in (*donors, *receivers)
            ),
        )
    )
    if set(ids) & references:
        raise ValueError("Reference chemistry overlap")
    output = folder / "source"
    output.mkdir(exist_ok=True)
    records = []
    for s in (*donors, *receivers):
        chosen = plates[
            (plates.Metadata_Source == f"source_{s}")
            & plates.Metadata_Plate.isin(selected[s])
        ]
        records += chosen.to_dict("records")
    (folder / "registry.json").write_text(
        json.dumps(
            dict(
                compounds=ids,
                plates=records,
                joint_eligible=len(common),
                donors=donors,
                receivers=receivers,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        "Selected",
        len(ids),
        len(records),
        {s: len(selected[s]) for s in selected},
        flush=True,
    )
    fetch(
        output,
        (*donors, *receivers),
        plates=records,
        manifest="production_profiles.json",
    )


def read_wells(source, ro, row, permitted, features=FEATURES):
    name = row["projection"]
    file = source / name
    cols = (
        pq.read_table(file, columns=["Metadata_Well"])
        .to_pandas()
        .Metadata_Well.astype(str)
    )
    annotations = ro.reindex(cols).Metadata_JCP2022
    coords = layout(cols)
    allowed = annotations.isin(permitted).to_numpy()
    well = cols[allowed].tolist()
    if not well:
        return (
            annotations[allowed].to_numpy(),
            coords[allowed],
            np.empty((0, len(features))),
        )
    t = (
        pq.read_table(
            file,
            columns=["Metadata_Well", *features],
            filters=[("Metadata_Well", "in", well)],
        )
        .to_pandas()
        .set_index("Metadata_Well")
        .reindex(well)
    )
    return (
        annotations[allowed].to_numpy(),
        coords[allowed],
        t[list(features)].replace([np.inf, -np.inf], np.nan).to_numpy(float),
    )


def acquire(folder, stage, nuclear=False):
    if stage == "truth" and not (folder / "seal.json").exists():
        raise ValueError("Freeze required")
    specs = json.loads((folder / "registry.json").read_text())
    source = folder / "source"
    manifest = json.loads((source / "production_profiles.json").read_text())
    meta = pd.read_csv(folder.parent / "source" / "well.csv.gz", dtype=str)
    ids = np.array(specs["compounds"])
    anc = np.array([role(n) for n in ids])
    store = {"ids": ids, "anchor": anc, "features": np.array(FEATURES)}
    donors = tuple(specs.get("donors", DONORS))
    receivers = tuple(specs.get("receivers", RECEIVERS))
    omissions = {}
    for s in (*donors, *receivers):
        if stage == "truth" and s in donors:
            continue
        physical = [r for r in manifest if r["Metadata_Source"] == f"source_{s}"]
        lookup = {
            p: g.set_index("Metadata_Well")
            for p, g in meta[
                (meta.Metadata_Source == f"source_{s}")
                & meta.Metadata_Plate.isin([r["Metadata_Plate"] for r in physical])
            ].groupby("Metadata_Plate")
        }
        retained = []
        mads = []
        for row in physical:
            plate = row["Metadata_Plate"]
            _, _, vals = read_wells(source, lookup[plate], row, {VEHICLE})
            if len(vals) < 12 or np.isfinite(vals).sum(0).min() < 8:
                omissions[plate] = "too few usable vehicle observations"
                continue
            mad = np.nanmedian(abs(vals - np.nanmedian(vals, axis=0)), axis=0) * 1.4826
            mads.append(mad)
            retained.append(row)
        scales = np.array(mads)
        scales[scales <= 0] = np.nan
        floor = 0.25 * np.nanmedian(scales, axis=0)
        if not np.isfinite(floor).all():
            raise ValueError(f"No finite vehicle scale for site {s}")
        subset = ids if s in donors else ids[anc if stage == "inputs" else ~anc]
        prof = []
        coord = []
        plate_ids = []
        batch = []
        nuclei = []
        for row in retained:
            plate = row["Metadata_Plate"]
            r = lookup[plate]
            labels, xy, vals = read_wells(source, r, row, set(subset) | {VEHICLE})
            control = labels == VEHICLE
            normalized = normalize(vals, xy, control, scale_floor=floor)
            frame = pd.DataFrame(normalized, columns=FEATURES)
            frame["id"] = labels
            prof.append(frame.groupby("id").mean().reindex(ids).to_numpy())
            if nuclear and s in receivers and stage == "inputs":
                # Read only nuclear measurements of target compounds. Full body profile
                # projections above were restricted to vehicle and calibration compounds.
                nlab, nxy, nval = read_wells(
                    source, r, row, set(ids) | {VEHICLE}, FEATURES[8:]
                )
                norm = normalize(nval, nxy, nlab == VEHICLE, scale_floor=floor[8:])
                nuclear_frame = pd.DataFrame(norm, columns=FEATURES[8:])
                nuclear_frame["id"] = nlab
                nuclei.append(
                    nuclear_frame.groupby("id").mean().reindex(ids).to_numpy()
                )
            # Coordinates for the whole plate are public experimental assignments.
            whole = (
                pq.read_table(source / row["projection"], columns=["Metadata_Well"])
                .to_pandas()
                .Metadata_Well
            )
            design = pd.DataFrame(layout(whole), columns=["u", "v"])
            design["id"] = r.reindex(whole).Metadata_JCP2022.to_numpy()
            coord.append(design.groupby("id").mean().reindex(ids).to_numpy())
            plate_ids.append(plate)
            batch.append(row["Metadata_Batch"])
        store[f"profile{s}"] = np.array(prof)
        store[f"coords{s}"] = np.array(coord)
        store[f"plates{s}"] = np.array(plate_ids)
        store[f"batches{s}"] = np.array(batch)
        if nuclei:
            store[f"nuclei{s}"] = np.array(nuclei)
        if (
            stage == "inputs"
            and s in receivers
            and np.isfinite(store[f"profile{s}"][:, ~anc]).any()
        ):
            raise ValueError("Holdout breached")
    np.savez_compressed(folder / (stage + ".npz"), **store)
    (folder / (stage + "_exclusions.json")).write_text(
        json.dumps(omissions, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["roster", "inputs", "truth"])
    p.add_argument("folder", type=Path)
    p.add_argument("--nuclear", action="store_true")
    a = p.parse_args()
    if a.stage == "roster":
        roster(a.folder)
    else:
        acquire(a.folder, a.stage, a.nuclear)
