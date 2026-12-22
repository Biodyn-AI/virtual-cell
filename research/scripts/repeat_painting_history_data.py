"""Generate two new, chemically disjoint, donor-free nuclear-to-cell-body assay panels."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow import fs
from pyarrow import parquet as pq
from repeat_painting_data import VEHICLE, layout
from repeat_painting_euopenscreen import normalized
from repeat_painting_fetch import FEATURES

SITES = (7, 15)


def stable(*parts):
    return hashlib.sha256(
        "/".join(("history-shape-v1", *map(str, parts))).encode()
    ).digest()


def balanced_plates(plates, limit):
    grouped = []
    for batch, rows in plates.groupby("Metadata_Batch", sort=True):
        names = sorted(rows.Metadata_Plate.unique(), key=lambda p: stable("plate", p))
        grouped.extend(
            (rank, stable("batch", batch), name) for rank, name in enumerate(names)
        )
    return [name for _, _, name in sorted(grouped)[:limit]]


def register(root):
    from rdkit import RDLogger
    from repeat_painting_scaffold import verified

    folder = root / "historical_transfer"
    folder.mkdir(exist_ok=True)
    plates = pd.read_csv(root / "source/plate.csv.gz", dtype=str)
    wells = pd.read_csv(root / "source/well.csv.gz", dtype=str).merge(
        plates, on=["Metadata_Source", "Metadata_Plate"], validate="many_to_one"
    )
    structures = (
        pd.read_csv(
            root / "euopenscreen/jump_chemical_parents.csv.gz",
            dtype=str,
            keep_default_na=False,
        )
        .set_index("id", verify_integrity=True)
        .parent
    )
    structures = structures[structures.ne("")]
    conn = structures.str.split("-").str[0]
    past = set(
        pd.read_csv(root / "scaffold/mapping.csv.gz", dtype=str).connectivity.dropna()
    )
    past.update(
        pd.read_csv(root / "next_u2os_metadata/roster.csv.gz", dtype=str).connectivity
    )
    past.update(
        conn.reindex(
            wells.loc[
                wells.Metadata_PlateType.eq("TARGET2"), "Metadata_JCP2022"
            ].unique()
        ).dropna()
    )
    used = set()
    for suite in (
        "production",
        "nuclear",
        "confirmation_a",
        "confirmation_b",
        "confirmation_c",
        "confirmation_d",
    ):
        reg = json.loads((root / suite / "registry.json").read_text())
        past.update(conn.reindex(reg["compounds"]).dropna())
        used.update((p["Metadata_Source"], p["Metadata_Plate"]) for p in reg["plates"])
    eu = json.loads((root / "euopenscreen/registry.json").read_text())["compounds"]
    eu_keys = pd.read_csv(root / "euopenscreen/chemistry.csv.gz", dtype=str)
    past.update(eu_keys.loc[eu_keys.id.isin(eu), "connectivity"].dropna())
    sources = [f"source_{s}" for s in SITES]
    w = wells[
        wells.Metadata_Source.isin(sources) & wells.Metadata_PlateType.eq("COMPOUND")
    ].copy()
    keep = [(s, p) not in used for s, p in zip(w.Metadata_Source, w.Metadata_Plate)]
    w = w.loc[keep].copy()
    w["id"] = w.Metadata_JCP2022.map(structures)
    w["connectivity"] = w.id.str.split("-").str[0]
    eligible = w[w.id.notna() & ~w.connectivity.isin(past)].copy()
    chosen = eligible.groupby("connectivity").id.min()
    eligible = eligible[eligible.id.eq(eligible.connectivity.map(chosen))].copy()
    candidates = eligible[["Metadata_Source", "connectivity"]].drop_duplicates()
    chosen_site = {
        c: min(v.Metadata_Source, key=lambda s: stable("site", c, s))
        for c, v in candidates.groupby("connectivity")
    }
    eligible = eligible[
        eligible.Metadata_Source.eq(eligible.connectivity.map(chosen_site))
    ].copy()
    public = pd.read_csv(
        root / "scaffold/source/compound.csv.gz", dtype=str, keep_default_na=False
    ).set_index("Metadata_JCP2022")
    RDLogger.DisableLog("rdApp.*")
    roster = []
    selected_plates = []
    selected_wells = []
    for site in sources:
        sub = eligible[eligible.Metadata_Source.eq(site)]
        physical = balanced_plates(
            sub[["Metadata_Plate", "Metadata_Batch"]].drop_duplicates(), 36
        )
        sub = sub[sub.Metadata_Plate.isin(physical)]
        chem = {}
        for ident, parts in sorted(
            sub.groupby("id"), key=lambda v: stable("retain", v[0])
        ):
            for accession in sorted(parts.Metadata_JCP2022.unique()):
                value, status = verified(public.loc[[accession]].to_dict("records"))
                if value and value.get("parent_key") == ident:
                    chem[ident] = {
                        "id": ident,
                        "site": int(site.split("_")[1]),
                        "anchor": int.from_bytes(
                            stable("anchor", ident.split("-")[0]), "big"
                        )
                        % 3
                        == 0,
                        "connectivity": value["connectivity"],
                        "scaffold": value["scaffold"],
                        "verified": status,
                    }
                    break
            if len(chem) == 1536:
                break
        roster.extend(chem.values())
        selected_plates.extend(
            plates[
                plates.Metadata_Source.eq(site) & plates.Metadata_Plate.isin(physical)
            ].to_dict("records")
        )
        ss = sub[sub.id.isin(chem)]
        v = w[
            w.Metadata_Source.eq(site)
            & w.Metadata_Plate.isin(physical)
            & w.Metadata_JCP2022.eq(VEHICLE)
        ].assign(id="DMSO")
        selected_wells.extend(
            pd.concat([ss, v])[
                ["Metadata_Source", "Metadata_Plate", "Metadata_Well", "id"]
            ].to_dict("records")
        )
    table = pd.DataFrame(roster).sort_values("id")
    if not table.connectivity.is_unique or set(table.connectivity) & past:
        raise ValueError("Overlapping historical or new chemical groups")
    table.to_csv(folder / "chemistry.csv.gz", index=False)
    pd.DataFrame(selected_wells).to_csv(folder / "wells.csv.gz", index=False)
    spec = {
        "receivers": list(SITES),
        "donors": [],
        "compounds": table.id.tolist(),
        "plates": selected_plates,
        "historical_excluded_connectivities": len(past),
        "prior_used_plates": len(used),
    }
    (folder / "registry.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(table.groupby(["site", "anchor"]).size().to_string())


def seven_body_registry(folder):
    primary = folder.parent / "historical_transfer"
    folder.mkdir(exist_ok=True)
    table = pd.read_csv(primary / "chemistry.csv.gz")
    table = table[table.site.eq(7)].copy()
    table.to_csv(folder / "chemistry.csv.gz", index=False)
    wells = pd.read_csv(primary / "wells.csv.gz", dtype=str)
    wells[wells.Metadata_Source.eq("source_7")].to_csv(
        folder / "wells.csv.gz", index=False
    )
    registry = json.loads((primary / "registry.json").read_text())
    registry.update(
        receivers=[7],
        compounds=table.id.tolist(),
        features=[f for f in FEATURES if f != "Cells_AreaShape_FormFactor"],
        plates=[p for p in registry["plates"] if p["Metadata_Source"] == "source_7"],
    )
    (folder / "registry.json").write_text(json.dumps(registry, indent=2) + "\n")


def projected_fields(
    wells, labels, anchors, queries, stage, select, paired_features=FEATURES
):
    labels = labels.reindex(wells)
    xy = pd.DataFrame(layout(wells), index=wells, columns=["u", "v"])
    cal = anchors if stage == "inputs" else queries
    allowed = labels.index[labels.isin(cal | {"DMSO"})].tolist()
    body = select(allowed, paired_features)
    nuc = None
    if stage == "inputs":
        known = labels.index[labels.isin(anchors | queries | {"DMSO"})].tolist()
        nuc = select(known, FEATURES[8:])
    return labels, xy, body, nuc


def verify_release(root):
    for suite in ("historical_transfer", "historical_transfer_7body"):
        folder = root / suite
        receipt = json.loads((folder / "release.json").read_text())
        files = receipt["sha256"]
        if "inputs.npz" not in files or not any(
            name.endswith(".npz") and name != "inputs.npz" for name in files
        ):
            raise ValueError(
                "Numeric predictions and their exact input seal are required"
            )
        for name, sha in files.items():
            with (folder / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                    raise ValueError(f"Sealed {name} has changed")


def build(folder, stage):
    if stage == "truth":
        verify_release(folder.parent)
    registry = json.loads((folder / "registry.json").read_text())
    features = registry.get("features", FEATURES)
    if features[-8:] != FEATURES[8:] or not set(features).issubset(FEATURES):
        raise ValueError("An unregistered nuclear panel was requested")
    base = pd.read_csv(folder / "chemistry.csv.gz")
    order = np.array(registry["compounds"])
    anchor = base.set_index("id").loc[order, "anchor"].to_numpy(bool)
    anchors = set(order[anchor])
    queries = set(order[~anchor])
    definitions = pd.read_csv(folder / "wells.csv.gz", dtype=str)
    s3 = fs.S3FileSystem(anonymous=True, region="us-east-1", connect_timeout=20)
    output = {"ids": order, "anchor": anchor, "features": np.array(features)}
    audit = {}

    def read_plate(record):
        site, batch, plate = (
            record["Metadata_" + k] for k in ("Source", "Batch", "Plate")
        )
        key = f"cellpainting-gallery/cpg0016-jump/{site}/workspace/profiles/{batch}/{plate}/{plate}.parquet"
        labels = (
            definitions.loc[
                definitions.Metadata_Source.eq(site)
                & definitions.Metadata_Plate.eq(plate)
            ]
            .set_index("Metadata_Well", verify_integrity=True)
            .id
        )
        wells = (
            pq.read_table(key, filesystem=s3, columns=["Metadata_Well"])
            .column(0)
            .to_pylist()
        )
        if len(set(wells)) != len(wells):
            raise ValueError("Duplicate physical well")

        def select(wells, features):
            return (
                pq.read_table(
                    key,
                    filesystem=s3,
                    columns=["Metadata_Well", *features],
                    filters=[("Metadata_Well", "in", wells)],
                )
                .to_pandas()
                .set_index("Metadata_Well")
                .replace([np.inf, -np.inf], np.nan)
            )

        return (
            plate,
            batch,
            *projected_fields(wells, labels, anchors, queries, stage, select, features),
        )

    for site in registry["receivers"]:
        records = [
            p for p in registry["plates"] if p["Metadata_Source"] == f"source_{site}"
        ]
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(read_plate, records))
        valid = []
        mads = []
        for row in rows:
            plate, _, labels, _, body, _ = row
            v = body.loc[labels.reindex(body.index).eq("DMSO")].to_numpy(float)
            if len(v) < 12 or np.isfinite(v).sum(0).min() < 8:
                audit[plate] = "too few finite DMSO wells"
                continue
            mad = np.nanmedian(np.abs(v - np.nanmedian(v, 0)), 0) * 1.4826
            valid.append(row)
            mads.append(mad)
        scales = np.asarray(mads)
        scales[scales <= 0] = np.nan
        floor = 0.25 * np.nanmedian(scales, axis=0)
        if not np.isfinite(floor).all():
            raise ValueError("Incomplete vehicle scale")
        profiles = []
        nuclei = []
        coords = []
        physical = []
        batches = []
        for plate, batch, labels, xy, body, nuc in valid:
            profiles.append(normalized(body, labels, xy, floor, order).astype("f4"))
            coords.append(
                xy.groupby(labels.to_numpy()).mean().reindex(order).to_numpy("f4")
            )
            if nuc is not None:
                nuclei.append(
                    normalized(nuc, labels, xy, floor[-8:], order).astype("f4")
                )
            physical.append(plate)
            batches.append(batch)
        output[f"profile{site}"] = np.array(profiles)
        output[f"coords{site}"] = np.array(coords)
        output[f"plates{site}"] = np.array(physical)
        output[f"batches{site}"] = np.array(batches)
        if nuclei:
            output[f"nuclei{site}"] = np.array(nuclei)
            if np.isfinite(output[f"profile{site}"][:, ~anchor]).any():
                raise ValueError("Held cell-body values in masked inputs")
        print(site, stage, len(physical), flush=True)
    dest = folder / f"{stage}.npz"
    with dest.with_suffix(".partial").open("wb") as file:
        np.savez_compressed(file, **output)
    dest.with_suffix(".partial").replace(dest)
    (folder / f"{stage}_exclusions.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["registry", "inputs", "truth"])
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    if a.stage == "registry":
        if a.folder.name == "historical_transfer_7body":
            seven_body_registry(a.folder)
        else:
            register(a.folder.parent)
    else:
        build(a.folder, a.stage)
