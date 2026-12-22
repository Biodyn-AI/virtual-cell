"""Generate role-restricted EU-OPENSCREEN well projections for the frozen HepG2 benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from repeat_painting_data import layout, normalize, role
from repeat_painting_fetch import FEATURES

SITES = {21: "FMP", 22: "IMTM", 23: "MEDINA", 24: "USC"}
EU_FEATURES = [s.replace("Nuclei_", "Nuc_") for s in FEATURES]


def permitted_fields(opener, wells, permitted, features):
    """Skip disallowed CSV rows before converting numeric cell-body measurements."""
    skip = [i + 1 for i, well in enumerate(wells) if well not in permitted]
    with opener() as raw:
        table = pd.read_csv(raw, usecols=["Metadata_Well", *features], skiprows=skip)
    return (
        table.set_index("Metadata_Well")
        .reindex(columns=features)
        .replace([np.inf, -np.inf], np.nan)
    )


def annotations(folder, site):
    base = folder / "annotations"
    name = (
        "*Annotation_Bioactives_HepG2.csv"
        if site == 21
        else f"*Annotation*{SITES[site]}_HepG2.csv"
    )
    (file,) = base.glob(name)
    labels = pd.read_csv(file, dtype=str, keep_default_na=False)
    return (
        labels.set_index(
            ["Metadata_Plate", "Metadata_Batch", "Metadata_Well"], verify_integrity=True
        )
        .sort_index()
        .Metadata_EOS
    )


def projection(folder, row, labels, eligible, anchors, stage):
    site = int(row["Metadata_Source"].split("_")[1])
    physical = row["Metadata_Plate"]
    with zipfile.ZipFile(folder / "Aggregated_Profiles.zip") as archive:

        def reopen():
            return archive.open(row["member"])

        with reopen() as stream:
            meta = pd.read_csv(
                stream,
                usecols=["Metadata_Well", "Metadata_Plate", "Metadata_Batch"],
                dtype=str,
            )
        wells = meta.Metadata_Well.tolist()
        if len(set(wells)) != len(wells):
            raise ValueError(f"Duplicated physical well in {physical}")
        lib, rep = row["library"], row["replicate"]
        if set(meta.Metadata_Plate) != {lib if site == 21 else f"{lib}_{rep}"}:
            raise ValueError(f"File and public plate identity conflict at {physical}")
        ids = labels.loc[lib, rep].reindex(wells)
        if ids.isna().any():
            raise ValueError(f"Undesignated wells at {physical}")
        coordinates = pd.DataFrame(layout(wells), index=wells, columns=["u", "v"])
        wanted = (
            eligible
            if site == 21
            else anchors if stage == "inputs" else eligible - anchors
        )
        body_wells = set(ids.index[ids.isin(wanted | {"DMSO"})])
        body = permitted_fields(reopen, wells, body_wells, EU_FEATURES)
        nuclei = None
        if site != 21 and stage == "inputs":
            nuc_wells = set(ids.index[ids.isin(eligible | {"DMSO"})])
            nuclei = permitted_fields(reopen, wells, nuc_wells, EU_FEATURES[8:])
        return row, ids, coordinates, body, nuclei


def normalized(table, ids, coordinates, scales, order):
    label = ids.reindex(table.index)
    values = normalize(
        table.to_numpy(float),
        coordinates.loc[table.index].to_numpy(),
        label.eq("DMSO").to_numpy(),
        scale_floor=scales,
    )
    return (
        pd.DataFrame(values, index=label.to_numpy())
        .groupby(level=0)
        .mean()
        .reindex(order)
        .to_numpy()
    )


def verify_banks(root, suite):
    from repeat_painting_alignment_score import digest
    from repeat_painting_confirmation_score import verify_manifest

    location = root / suite
    receipts = json.loads((location / "seal.json").read_text())
    for name, checksum in receipts.items():
        if digest(location / name) != checksum:
            raise ValueError(f"Original numerical seal changed for {name}")
    for family in ("covariance", "spatial", "alignment"):
        verify_manifest(root / family / suite, "forecast.sha256")
    verify_manifest(location / "replicate_aware", "forecast.sha256")
    for site in (22, 23, 24):
        verify_manifest(root / "foundation" / suite, f"site{site}.sha256")


def build(folder, stage, receipts=()):
    if stage == "truth":
        for suite in ("euopenscreen", "euopenscreen_plate"):
            verify_banks(folder.parent, suite)
        if not all(p.is_file() for p in receipts):
            raise ValueError("Missing additional requested forecast receipt")
    registry = json.loads((folder / "registry.json").read_text())
    ids = np.array(registry["compounds"])
    anc = np.array([role(s) for s in ids])
    eligible = set(ids)
    anchors = set(ids[anc])
    output = {"ids": ids, "anchor": anc, "features": np.array(FEATURES)}
    omissions = {}
    for site in SITES:
        if site == 21 and stage == "truth":
            continue
        labels = annotations(folder, site)
        selected = sorted(
            (r for r in registry["plates"] if r["Metadata_Source"] == f"source_{site}"),
            key=lambda r: (r["library"], r["replicate"]),
        )
        with ThreadPoolExecutor(max_workers=4) as pool:
            reads = list(
                pool.map(
                    lambda row: projection(
                        folder, row, labels, eligible, anchors, stage
                    ),
                    selected,
                )
            )
        retained = []
        mads = []
        for row, label, xy, body, nuclei in reads:
            vehicle = body[label.reindex(body.index).eq("DMSO").to_numpy()].to_numpy(
                float
            )
            if len(vehicle) < 12 or np.isfinite(vehicle).sum(0).min() < 8:
                omissions[row["Metadata_Plate"]] = "Too few finite vehicle wells"
                continue
            mad = (
                np.nanmedian(abs(vehicle - np.nanmedian(vehicle, axis=0)), axis=0)
                * 1.4826
            )
            mads.append(mad)
            retained.append((row, label, xy, body, nuclei))
        scales = np.array(mads)
        scales[scales <= 0] = np.nan
        floor = 0.25 * np.nanmedian(scales, axis=0)
        if not np.isfinite(floor).all():
            raise ValueError(f"No finite vehicle floor for {site}")
        profiles = []
        positions = []
        nuc = []
        plates = []
        replicates = []
        for row, label, xy, body, nuclei in retained:
            profiles.append(normalized(body, label, xy, floor, ids))
            positions.append(
                xy.groupby(label.to_numpy()).mean().reindex(ids).to_numpy()
            )
            plates.append(row["Metadata_Plate"])
            replicates.append(row["replicate"])
            if nuclei is not None:
                nuc.append(normalized(nuclei, label, xy, floor[8:], ids))
        output[f"profile{site}"] = np.array(profiles)
        output[f"coords{site}"] = np.array(positions)
        output[f"plates{site}"] = np.array(plates)
        output[f"batches{site}"] = np.array(replicates)
        if nuc:
            output[f"nuclei{site}"] = np.array(nuc)
        if (
            stage == "inputs"
            and site != 21
            and np.isfinite(output[f"profile{site}"][:, ~anc]).any()
        ):
            raise ValueError("Held body entered inputs")
    with (folder / f"{stage}.partial").open("wb") as stream:
        np.savez_compressed(stream, **output)
    (folder / f"{stage}.partial").replace(folder / f"{stage}.npz")
    (folder / f"{stage}_exclusions.json").write_text(
        json.dumps(omissions, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["inputs", "truth"])
    p.add_argument("folder", type=Path)
    p.add_argument("--receipt", type=Path, action="append", default=[])
    args = p.parse_args()
    build(args.folder, args.stage, args.receipt)
