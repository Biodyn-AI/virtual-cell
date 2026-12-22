"""Register independent human-cell acquisitions, mask held body assays, and release them from sealed forecasts."""

import argparse
import hashlib
import json
from functools import reduce
from operator import or_
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from repeat_painting_data import layout
from repeat_painting_euopenscreen import normalized
from repeat_painting_external_history_fetch import SERVIER_ANNOTATIONS, SOURCES
from repeat_painting_fetch import FEATURES

SITES = (41, 42)


def stable(*parts):
    return hashlib.sha256(
        "/".join(("external-shape-history-v1", *map(str, parts))).encode()
    ).digest()


def distinct_wells(frame):
    unique = frame.drop_duplicates()
    if unique.duplicated(["plate", "well"]).any():
        raise ValueError(
            "A physical well has conflicting annotations or measurement rows"
        )
    return unique


def exclusive_roster(frame, past):
    unique = (
        frame[~frame.connectivity.isin(past)].drop_duplicates(["site", "id"]).copy()
    )
    unique["site_priority"] = [
        stable("site", c, s) for c, s in zip(unique.connectivity, unique.site)
    ]
    unique = unique.sort_values(
        ["connectivity", "site_priority", "id"]
    ).drop_duplicates("connectivity")
    unique["anchor"] = unique.connectivity.map(
        lambda c: int.from_bytes(stable("anchor", c), "big") % 3 == 0
    )
    return unique.drop(columns="site_priority").sort_values("id").reset_index(drop=True)


def prior_connectivities(root):
    parents = (
        pd.read_csv(
            root / "euopenscreen/jump_chemical_parents.csv.gz",
            dtype=str,
            keep_default_na=False,
        )
        .set_index("id")
        .parent
    )
    known = pd.read_csv(root / "scaffold/mapping.csv.gz", dtype=str)
    past = set(known.connectivity.dropna())
    past.update(pd.read_csv(root / "next_u2os_metadata/roster.csv.gz").connectivity)
    past.update(pd.read_csv(root / "historical_transfer/chemistry.csv.gz").connectivity)
    eu = json.loads((root / "euopenscreen/registry.json").read_text())["compounds"]
    mapping = pd.read_csv(root / "euopenscreen/chemistry.csv.gz", dtype=str)
    past.update(mapping.loc[mapping.id.isin(eu), "connectivity"].dropna())
    plates = pd.read_csv(root / "source/plate.csv.gz", dtype=str)
    wells = pd.read_csv(root / "source/well.csv.gz", dtype=str)
    target = wells.merge(
        plates[plates.Metadata_PlateType.eq("TARGET2")][
            ["Metadata_Source", "Metadata_Plate"]
        ],
        validate="many_to_one",
    )
    declared = set(target.Metadata_JCP2022.dropna())
    for panel in (
        "nuclear",
        "production",
        "confirmation_a",
        "confirmation_b",
        "confirmation_c",
        "confirmation_d",
    ):
        declared.update(
            json.loads((root / panel / "registry.json").read_text())["compounds"]
        )
    with np.load(root / "historical_transfer/history_verified.npz") as hist:
        # Some historic external rows already use full parent keys.
        for identity in np.unique(hist["id"]):
            if identity.startswith("JCP"):
                declared.add(identity)
            else:
                past.add(identity.split("-")[0])
    past.update(k.split("-")[0] for k in parents.reindex(list(declared)).dropna() if k)
    return past


def metadata(root, site):
    from rdkit import Chem, RDLogger
    from repeat_painting_scaffold import chemical, verified

    RDLogger.DisableLog("rdApp.*")
    folder, source = root / "historical_external", root / "new_study_metadata"
    if site == 41:
        rows = pq.read_table(
            folder / "source/site41.sparse.parquet", columns=SERVIER_ANNOTATIONS
        ).to_pandas()
        rows = rows.rename(
            columns={
                "meta_id_plate": "plate",
                "meta_id_well": "well",
                "meta_id_batch": "batch",
            }
        )
        dose = (
            rows.meta_concentration.eq(0.001)
            & rows.meta_concentration_unit.eq("mM")
            & rows.meta_perturbator_type.eq("trt")
        )
        control = (
            rows.meta_control_type.eq("negcon")
            & rows.meta_id_perturbator.eq("DMSO")
            & rows.meta_perturbator_type.eq("control")
        )
        treated = rows[dose].copy()
        chemistry = {}
        for smiles in treated.meta_smiles.dropna().unique():
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                value = chemical(mol)
                chemistry[smiles] = (value, "deposited_SMILES")
        treated["source_id"] = treated.meta_smiles
    else:
        cols = [
            "Metadata_Plate",
            "Metadata_Well",
            "Metadata_source",
            "Metadata_well_id",
            "Metadata_Compound",
            "Metadata_OASIS_ID",
            "Metadata_Concentration",
        ]
        rows = (
            pq.read_table(source / "axiom_metadata.parquet", columns=cols)
            .to_pandas()
            .rename(
                columns={
                    "Metadata_Plate": "plate",
                    "Metadata_Well": "well",
                    "Metadata_source": "batch",
                }
            )
        )
        control = rows.Metadata_Compound.eq("DMSO") & rows.Metadata_Concentration.eq(0)
        treated = rows[
            rows.Metadata_Concentration.eq(1.0) & ~rows.Metadata_Compound.eq("DMSO")
        ].copy()
        treated["source_id"] = treated.Metadata_OASIS_ID
        names = {
            "INCHIKEY": "Metadata_InChIKey",
            "INCHI_STRING": "Metadata_InChI",
            "SMILES": "Metadata_SMILES",
        }
        compounds = pd.read_csv(
            source / "oasis_compound_list.csv", dtype=str, keep_default_na=False
        )
        chemistry = {}
        for accession, records in compounds[
            compounds.OASIS_ID.isin(treated.source_id.dropna())
        ].groupby("OASIS_ID"):
            value, status = verified(
                records[list(names)].rename(columns=names).to_dict("records")
            )
            if value and "parent_key" in value:
                chemistry[accession] = (value, status)
    whole = distinct_wells(rows[["plate", "well", "batch"]])
    if whole.groupby("plate").batch.nunique().max() != 1:
        raise ValueError("Physical barcode has multiple source batches")
    vehicles = distinct_wells(
        rows.loc[control, ["plate", "well", "batch"]].assign(id="DMSO")
    )
    mapped = treated[treated.source_id.isin(chemistry)].copy()
    mapped["id"] = mapped.source_id.map(lambda k: chemistry[k][0]["parent_key"])
    # The same parent can appear under multiple supplier IDs; preserve one physical well.
    assayed = distinct_wells(mapped[["plate", "well", "batch", "id"]])
    chem = pd.DataFrame(
        [
            {
                "site": site,
                "id": v["parent_key"],
                "connectivity": v["connectivity"],
                "scaffold": v["scaffold"],
                "verified": status,
            }
            for v, status in chemistry.values()
        ]
    )
    audit = {
        "site": site,
        "metadata_rows": len(rows),
        "unique_deposited_wells": len(whole),
        "deposited_plates": whole.plate.nunique(),
        "deposited_batches": whole.batch.nunique(),
        "dose_rows": len(treated),
        "dose_unique_wells": len(treated[["plate", "well"]].drop_duplicates()),
        "missing_or_unverified_dose_rows": int(
            (~treated.source_id.isin(chemistry)).sum()
        ),
        "verified_dose_parents": chem.id.nunique(),
        "mapped_dose_wells": len(assayed),
        "vehicle_wells": len(vehicles),
    }
    return whole, vehicles, assayed, chem, audit


def register(root):
    folder = root / "historical_external"
    sources = {s: metadata(root, s) for s in SITES}
    past = prior_connectivities(root)
    allchem = pd.concat([x[3] for x in sources.values()])
    roster = exclusive_roster(allchem, past)
    if not roster.connectivity.is_unique or set(roster.connectivity) & past:
        raise ValueError("Chemical independence failed")
    roster.to_csv(folder / "chemistry.csv.gz", index=False)
    registrations, selected_wells, full_layout, audits = [], [], [], {}
    for site, (whole, vehicles, assay, chemistry, audit) in sources.items():
        local = roster[roster.site.eq(site)]
        selected = assay[assay.id.isin(local.id)]
        plate_info = (
            selected[["batch", "plate"]]
            .drop_duplicates()
            .sort_values(["batch", "plate"])
        )
        vehicles = vehicles[vehicles.plate.isin(plate_info.plate)]
        selected_wells.append(
            distinct_wells(pd.concat([selected, vehicles])).assign(site=site)
        )
        full_layout.append(whole[whole.plate.isin(plate_info.plate)].assign(site=site))
        registrations.extend(
            {
                "Metadata_Source": f"source_{site}",
                "Metadata_Batch": r.batch,
                "Metadata_Plate": r.plate,
            }
            for r in plate_info.itertuples()
        )
        repeats = selected.groupby("id").plate.nunique()
        audit.update(
            eligible_before_cross_site=chemistry.loc[
                ~chemistry.connectivity.isin(past), "connectivity"
            ].nunique(),
            registered_parents=len(local),
            anchors=int(local.anchor.sum()),
            held=int((~local.anchor).sum()),
            physical_plates=len(plate_info),
            batches=plate_info.batch.nunique(),
            retained_vehicle=len(vehicles),
            replicate_plate_range=[
                int(repeats.min()),
                float(repeats.median()),
                int(repeats.max()),
            ],
        )
        audits[str(site)] = audit
    pd.concat(selected_wells).to_csv(folder / "wells.csv.gz", index=False)
    pd.concat(full_layout).to_csv(folder / "layout.csv.gz", index=False)
    spec = {
        "receivers": list(SITES),
        "donors": [],
        "compounds": roster.id.tolist(),
        "plates": registrations,
        "features": FEATURES,
        "historical_excluded_connectivities": len(past),
        "target_micromolar": 1.0,
    }
    (folder / "registry.json").write_text(json.dumps(spec, indent=2) + "\n")
    (folder / "registry_audit.json").write_text(json.dumps(audits, indent=2) + "\n")
    print(json.dumps(audits, indent=2), flush=True)


def allowed_rows(labels, anchors, query, stage):
    paired = labels[
        labels.id.isin((anchors if stage == "inputs" else query) | {"DMSO"})
    ]
    nuclei = (
        labels[labels.id.isin(anchors | query | {"DMSO"})]
        if stage == "inputs"
        else labels.iloc[:0]
    )
    return paired, nuclei


def project(dataset, site, allowed, features):
    plate, well = SOURCES[site][-2:]
    names = [f.lower() for f in features] if site == 41 else features
    # Match physical keys jointly. Reused well addresses from another plate must stay masked.
    groups = allowed.groupby("plate")
    predicate = reduce(
        or_,
        (
            (ds.field(plate) == p) & ds.field(well).isin(g.well.tolist())
            for p, g in groups
        ),
    )
    table = dataset.to_table(
        columns=[plate, well, *names], filter=predicate
    ).to_pandas()
    table = table.rename(
        columns={plate: "plate", well: "well", **dict(zip(names, features))}
    ).replace([np.inf, -np.inf], np.nan)
    if site == 41:
        table[features] = table[features].replace(-9999.0, np.nan)
    table = distinct_wells(table)
    actual = pd.MultiIndex.from_frame(table[["plate", "well"]])
    permitted = pd.MultiIndex.from_frame(allowed[["plate", "well"]])
    if not actual.isin(permitted).all():
        raise ValueError("A physical well crossed the prespecified assay mask")
    return table, len(permitted.difference(actual))


def seven_registry(root):
    import shutil

    original = root / "historical_external"
    folder = root / "historical_external_7body"
    folder.mkdir(exist_ok=True)
    spec = json.loads((original / "registry.json").read_text())
    spec["features"] = [
        name for name in FEATURES if name != "Cells_AreaShape_FormFactor"
    ]
    (folder / "registry.json").write_text(json.dumps(spec, indent=2) + "\n")
    for filename in (
        "chemistry.csv.gz",
        "wells.csv.gz",
        "layout.csv.gz",
        "registry_audit.json",
        "selector_receipt.json",
    ):
        shutil.copyfile(original / filename, folder / filename)


def verify_release(root):
    from repeat_painting_study import digest

    for name, sites in (
        ("historical_external", [42]),
        ("historical_external_7body", [41, 42]),
    ):
        folder = root / name
        receipt = json.loads((folder / "release.json").read_text())["sha256"]
        if "inputs.npz" not in receipt or not all(
            any(f"{site}.npz" in n for n in receipt) for site in sites
        ):
            raise ValueError(f"{name} requires sealed forecasts at all evaluable sites")
        for path, checksum in receipt.items():
            if digest(folder / path) != checksum:
                raise ValueError(f"Sealed {path} changed")
    if not (root / "historical_transfer/external_nomination.json").is_file():
        raise ValueError("Historical nominee must be selected before external scoring")


def build(root, stage, panel="historical_external"):
    folder = root / panel
    if stage == "truth":
        verify_release(root)
    registry = json.loads((folder / "registry.json").read_text())
    features = registry["features"]
    chem = pd.read_csv(folder / "chemistry.csv.gz").set_index(
        "id", verify_integrity=True
    )
    order = np.array(registry["compounds"])
    anchor = chem.loc[order].anchor.to_numpy(bool)
    labels = pd.read_csv(folder / "wells.csv.gz")
    allwell = pd.read_csv(folder / "layout.csv.gz")
    output = {"ids": order, "anchor": anchor, "features": np.array(features)}
    audit = {}
    for site in SITES:
        src = ds.dataset(
            root / "historical_external" / f"source/site{site}.sparse.parquet",
            format="parquet",
        )
        wells = labels[labels.site.eq(site)]
        paired, nuclei = allowed_rows(
            wells, set(order[anchor]), set(order[~anchor]), stage
        )
        if stage == "truth" and site == 41 and len(features) == 16:
            # All 92 physical plates failed vehicle-only eligibility; no held bodies are needed here.
            audit[str(site)] = json.loads(
                (folder / "inputs_exclusions.json").read_text()
            )[str(site)]
            continue
        body, missing_body = project(src, site, paired, features)
        nuc, missing_nuc = (
            project(src, site, nuclei, FEATURES[8:])
            if stage == "inputs"
            else (None, None)
        )
        tables, mads, omitted = [], [], {}
        for rec in registry["plates"]:
            if rec["Metadata_Source"] != f"source_{site}":
                continue
            p, b = rec["Metadata_Plate"], rec["Metadata_Batch"]
            # Full deposited plate footprint sets coordinates before restricting to allowed numeric rows.
            pos = allwell.loc[allwell.site.eq(site) & allwell.plate.eq(p), "well"]
            xy = pd.DataFrame(layout(pos), index=pos, columns=["u", "v"])
            label = (
                wells.loc[wells.plate.eq(p)]
                .set_index("well", verify_integrity=True)
                .id.reindex(pos)
            )
            sub = body.loc[body.plate.eq(p)].set_index("well")[features]
            vehicle = sub[label.reindex(sub.index).eq("DMSO")].to_numpy(float)
            if len(vehicle) < 12 or np.isfinite(vehicle).sum(0).min() < 8:
                omitted[p] = {
                    "vehicle": len(vehicle),
                    "finite": np.isfinite(vehicle).sum(0).tolist(),
                }
                continue
            mads.append(
                1.4826 * np.nanmedian(np.abs(vehicle - np.nanmedian(vehicle, 0)), 0)
            )
            known = (
                nuc.loc[nuc.plate.eq(p)].set_index("well")[FEATURES[8:]]
                if nuc is not None
                else None
            )
            tables.append((p, b, xy, label, sub, known))
        if not tables:
            audit[str(site)] = {
                "plates": 0,
                "excluded": omitted,
                "reason": "no registered plates met vehicle completeness",
            }
            print(site, stage, "unevaluable", len(omitted), flush=True)
            continue
        scales = np.asarray(mads)
        scales[scales <= 0] = np.nan
        floor = 0.25 * np.nanmedian(scales, 0)
        if not np.isfinite(floor).all():
            raise ValueError(f"Site {site} has missing vehicle scale")
        profiles, nuclei_stack, coordinates, plates, batches = [], [], [], [], []
        for p, b, xy, label, sub, known in tables:
            profiles.append(normalized(sub, label, xy, floor, order).astype("f4"))
            coordinates.append(
                xy.groupby(label.to_numpy()).mean().reindex(order).to_numpy("f4")
            )
            if known is not None:
                nuclei_stack.append(
                    normalized(known, label, xy, floor[-8:], order).astype("f4")
                )
            plates.append(p)
            batches.append(b)
        for key, values in (
            ("profile", profiles),
            ("coords", coordinates),
            ("plates", plates),
            ("batches", batches),
        ):
            output[f"{key}{site}"] = np.array(values)
        if nuclei_stack:
            output[f"nuclei{site}"] = np.array(nuclei_stack)
            if np.isfinite(output[f"profile{site}"][:, ~anchor]).any():
                raise ValueError("Held cell bodies appeared in model inputs")
        audit[str(site)] = {
            "plates": len(plates),
            "excluded": omitted,
            "missing_source_body_wells": missing_body,
            "missing_source_nuclear_wells": missing_nuc,
        }
        print(site, stage, len(plates), len(omitted), flush=True)
    target = folder / f"{stage}.npz"
    with target.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, **output)
    target.with_suffix(".partial").replace(target)
    (folder / f"{stage}_exclusions.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["registry", "inputs", "truth"])
    p.add_argument("root", type=Path)
    p.add_argument("--seven-body", action="store_true")
    args = p.parse_args()
    if args.stage == "registry":
        if args.seven_body:
            seven_registry(args.root)
        else:
            register(args.root)
    else:
        build(
            args.root,
            args.stage,
            "historical_external_7body" if args.seven_body else "historical_external",
        )
