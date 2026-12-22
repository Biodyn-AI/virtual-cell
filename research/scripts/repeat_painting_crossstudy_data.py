"""Supply matched local calibration and protected target nuclei for the FMP/Broad U2OS assays."""

import argparse
import gzip
import hashlib
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from repeat_painting_alignment_score import digest
from repeat_painting_data import layout
from repeat_painting_euopenscreen import EU_FEATURES, normalized, permitted_fields
from repeat_painting_fetch import FEATURES, fetch

VEHICLE = "DMSO"


def assignments(root):
    metadata = root / "next_u2os_metadata"
    ids = (
        pd.read_csv(metadata / "roster.csv.gz")
        .set_index("parent", verify_integrity=True)
        .sort_index()
    )
    donors = pd.read_csv(metadata / "selected_donor_wells.csv.gz", dtype=str)
    all_wells = pd.read_csv(root / "source/well.csv.gz", dtype=str)
    all_plate = pd.read_csv(root / "source/plate.csv.gz", dtype=str)
    donor_plates = set(donors.Metadata_Plate)
    controls = all_wells[
        (all_wells.Metadata_Source == "source_2")
        & all_wells.Metadata_Plate.isin(donor_plates)
        & (all_wells.Metadata_JCP2022 == "JCP2022_033924")
    ].assign(parent=VEHICLE)
    cols = ["Metadata_Plate", "Metadata_Well", "parent"]
    dw = pd.concat([donors[cols], controls[cols]])
    broad = pd.read_csv(metadata / "selected_broad_wells.csv.gz", dtype=str)
    broad_plates = set(broad.Metadata_Plate)
    all_broad = pd.read_csv(metadata / "wawer_curated_metadata.csv.gz", dtype=str)
    bc = all_broad[
        all_broad.Metadata_Plate.isin(broad_plates)
        & all_broad.Metadata_pert_type.eq("control")
        & all_broad.Metadata_pert_id.eq("DMSO")
    ].assign(parent=VEHICLE)
    bw = pd.concat([broad[cols], bc[cols]])
    annotation = pd.read_csv(
        root
        / "euopenscreen/annotations/2023-05-23_Annotation_Bioactives_U2OS_Corrected.csv",
        dtype=str,
    )
    fmp = (
        pd.read_csv(metadata / "selected_fmp_treatments.csv.gz", dtype=str)
        .set_index("id")
        .parent_key.to_dict()
    )
    fmp[VEHICLE] = VEHICLE
    annotation["parent"] = annotation.Metadata_EOS.map(fmp)
    annotation = annotation[annotation.parent.notna()].copy()
    annotation["Metadata_Plate"] += "_" + annotation.Metadata_Batch

    def rows(df):
        # Multiple accessions for a physical well may only point to the same parent.
        distinct = df[cols].drop_duplicates()
        if distinct.duplicated(cols[:2]).any():
            raise ValueError("Conflicting physical-well treatment")
        return {
            key: v.set_index("Metadata_Well").parent
            for key, v in distinct.groupby("Metadata_Plate")
        }

    design = {2: rows(dw), 31: rows(annotation[cols]), 32: rows(bw)}
    bp = (
        broad.drop_duplicates("Metadata_Plate")
        .set_index("Metadata_Plate")
        .Metadata_Plate_Map_Name.to_dict()
    )
    jp = all_plate[
        (all_plate.Metadata_Source == "source_2")
        & all_plate.Metadata_Plate.isin(donor_plates)
    ]
    return ids, design, bp, jp


def acquire(folder):
    root = folder.parent
    ids, design, bp, jp = assignments(root)
    source = folder / "source"
    source.mkdir(exist_ok=True, parents=True)
    records = jp.to_dict("records")
    jump_manifest = source / "jump_profiles.json"
    if jump_manifest.is_file():
        prior = json.loads(jump_manifest.read_text())
        if {r["Metadata_Plate"] for r in prior} != set(jp.Metadata_Plate):
            raise ValueError("Wrong saved donor roster")
        for r in prior:
            with (source / r["projection"]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != r["sha256"]:
                    raise ValueError("Changed cached donor projection")
    else:
        fetch(source, [2], plates=records, manifest="jump_profiles.json")
    from pyarrow import fs

    s3 = fs.S3FileSystem(anonymous=True, region="us-east-1", connect_timeout=15)
    prefix = "cellpainting-gallery/cpg0012-wawer-bioactivecompoundprofiling/broad/workspace/profiles/CDRP"
    published = {
        p.path.split("/")[-1]
        for p in s3.get_file_info(fs.FileSelector(prefix))
        if p.is_file is False
    }
    raw_map_url = "https://cellpainting-gallery.s3.amazonaws.com/cpg0012-wawer-bioactivecompoundprofiling/broad/workspace/metadata/platemaps/CDRP/barcode_platemap.csv"
    deposited = set(pd.read_csv(raw_map_url, dtype=str).Assay_Plate_Barcode)
    if (published ^ deposited) & set(design[32]):
        raise ValueError(
            "Published raw inventory and original barcode map differ; inspect metadata"
        )
    missing = sorted(set(design[32]) - published)
    available = sorted(set(design[32]) & published)
    represented = set().union(*(set(design[32][n]) for n in available)) - {VEHICLE}
    missing_parents = sorted(set(ids.index[ids.broad]) - represented)
    audit = {
        "registered_plates": len(design[32]),
        "available_plates": len(available),
        "unavailable": missing,
        "available_registered_parents": len(represented),
        "registered_parents_without_raw_coverage": missing_parents,
        "release_prefix": prefix,
        "original_barcode_map": raw_map_url,
    }
    (source / "broad_availability.json").write_text(json.dumps(audit, indent=2) + "\n")

    def download(barcode):
        path = source / f"broad_{barcode}.csv.gz"
        url = f"https://cellpainting-gallery.s3.amazonaws.com/cpg0012-wawer-bioactivecompoundprofiling/broad/workspace/profiles/CDRP/{barcode}/{barcode}.csv.gz"
        head = requests.head(url, timeout=45)
        head.raise_for_status()
        size = int(head.headers["Content-Length"])
        etag = head.headers["ETag"].strip('"')
        if not path.exists():
            part = path.with_suffix(".partial")
            with (
                requests.get(url, timeout=90, stream=True) as resp,
                part.open("wb") as stream,
            ):
                resp.raise_for_status()
                for b in resp.iter_content(2**19):
                    stream.write(b)
            if part.stat().st_size != size:
                raise ValueError(f"Incomplete plate {barcode}")
            part.replace(path)
        with path.open("rb") as stream:
            md5 = hashlib.file_digest(stream, "md5").hexdigest()
        if len(etag) == 32 and md5 != etag:
            raise ValueError(f"Original Broad plate checksum changed {barcode}")
        return {
            "plate": barcode,
            "path": path.name,
            "url": url,
            "md5": md5,
            "etag": etag,
            "bytes": size,
        }

    with ThreadPoolExecutor(5) as pool:
        broad = list(pool.map(download, available))
    (source / "broad_manifest.json").write_text(json.dumps(broad, indent=2) + "\n")
    spec = {
        "donors": [2],
        "receivers": [31, 32],
        "compounds": ids.index.tolist(),
        "plates": records,
        "receiving_labs": {"31": "FMP U2OS", "32": "Broad CDRP U2OS"},
        "broad_layouts": bp,
    }
    (folder / "registry.json").write_text(json.dumps(spec, indent=2) + "\n")


def external_plate(opener, labels, features, allowed_body, allowed_nucleus):
    with opener() as handle:
        meta = pd.read_csv(handle, usecols=["Metadata_Well"], dtype=str)
    wells = meta.Metadata_Well.tolist()
    if len(set(wells)) != len(wells):
        raise ValueError("Duplicate raw physical well")
    lab = labels.reindex(wells)
    xy = pd.DataFrame(layout(wells), index=wells, columns=["u", "v"])
    selected = set(lab.index[lab.isin(allowed_body | {VEHICLE})])
    body = permitted_fields(opener, wells, selected, features)
    nucleus = None
    if allowed_nucleus is not None:
        selected = set(lab.index[lab.isin(allowed_nucleus | {VEHICLE})])
        nucleus = permitted_fields(opener, wells, selected, features[8:])
    return lab, xy, body, nucleus


def release_manifests():
    manifests = {}
    for cohort in ("crossstudy_u2os", "crossstudy_u2os_freshdonor"):
        manifests[f"{cohort}/seal.json"] = "forecasts.npz"
        manifests[f"{cohort}/replicate_aware/forecast.sha256"] = "forecasts.npz"
        for family in ("covariance", "alignment", "spatial", "conditional"):
            forecast = "predictions.npz" if family == "alignment" else "forecasts.npz"
            manifests[f"{family}/{cohort}/forecast.sha256"] = forecast
        for site in ("31", "32"):
            manifests[f"foundation/{cohort}/site{site}.sha256"] = f"site{site}.npz"
    return manifests


def verified_forecasts(root):
    root = root.resolve()
    materials = {}
    for filename, forecast in release_manifests().items():
        receipt = root / filename
        if receipt.suffix == ".json":
            files = json.loads(receipt.read_text())
        else:
            files = {
                name: sha
                for sha, name in (
                    line.split()
                    for line in receipt.read_text().splitlines()
                    if line.strip()
                )
            }
        if forecast not in files:
            raise ValueError(f"{filename} lacks a numerical prediction seal")
        for name, sha in files.items():
            path = (receipt.parent / name).resolve()
            if digest(path) != sha:
                raise ValueError(f"Sealed file changed: {path}")
            materials[str(path.relative_to(root))] = sha
        materials[filename] = digest(receipt)
    return dict(sorted(materials.items()))


def verify_issued_rosters(root):
    summary = {}
    for cohort in ("crossstudy_u2os", "crossstudy_u2os_freshdonor"):
        base = root / cohort
        source = np.load(base / "inputs.npz")
        original = np.load(base / "forecasts.npz")
        for site in ("31", "32"):
            anchors = set(original["anchors" + site])
            queries = set(original["ids" + site])
            expected_queries = set(source["ids"][~source["anchor"]])
            expected_calibrators = set(source["ids"][source["anchor"]])
            if not queries.issubset(expected_queries) or not anchors.issubset(
                expected_calibrators
            ):
                raise ValueError("A forecast crossed the calibration boundary")
            q = pd.Index(source["ids"]).get_indexer(list(queries))
            if np.isfinite(source["profile" + site][:, q]).any():
                raise ValueError("Receiving target leaked into numerical input")
            banks = {
                "virtual": base / "forecasts.npz",
                "replicate": base / "replicate_aware/forecasts.npz",
                "foundation": root / "foundation" / cohort / f"site{site}.npz",
            }
            for family in ("covariance", "spatial", "alignment", "conditional"):
                banks[family] = (
                    root
                    / family
                    / cohort
                    / ("predictions.npz" if family == "alignment" else "forecasts.npz")
                )
            methods = {"fixed_half_project_alignment"}
            for family, path in banks.items():
                with np.load(path) as bank:
                    query_ids = bank["ids" + site]
                    cal_ids = bank["anchors" + site]
                    labels = bank["labels" + site]
                    values = bank["values" + site]
                    if set(query_ids) != queries or len(query_ids) != len(queries):
                        raise ValueError(f"{family} issued different query identities")
                    if set(cal_ids) != anchors or len(cal_ids) != len(anchors):
                        raise ValueError(
                            f"{family} used different calibration identities"
                        )
                    if (
                        values.shape != (len(queries), len(labels), 8)
                        or not np.isfinite(values).all()
                    ):
                        raise ValueError(
                            f"{family} issued missing or malformed predictions"
                        )
                    if len(set(labels)) != len(labels):
                        raise ValueError(f"Duplicated method IDs in {family}")
                    methods.update(f"{family}/{k}" for k in labels)
            if len(methods) != 234 or "foundation/direct_median" not in methods:
                raise ValueError(
                    f"Incomplete registered forecast family: {len(methods)}"
                )
            summary[f"{cohort}/{site}"] = {
                "methods": len(methods),
                "anchors": len(anchors),
                "held": len(queries),
            }
        original.close()
        source.close()
    return summary


def release(root):
    target = root / "crossstudy_u2os/release.json"
    files = verified_forecasts(root)
    if target.exists():
        if json.loads(target.read_text())["sha256"] != files:
            raise ValueError(
                "An existing release references different numerical forecasts"
            )
        return
    if any(
        (root / n / "truth.npz").exists()
        for n in ("crossstudy_u2os", "crossstudy_u2os_freshdonor")
    ):
        raise ValueError("Cannot create a prospective seal after target release")
    receipt = {
        "utc": datetime.now(UTC).isoformat(),
        "sha256": files,
        "issued": verify_issued_rosters(root),
    }
    with target.open("x") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")


def build(folder, stage):
    root = folder.parent
    primary = root / "crossstudy_u2os"
    source = primary / "source"
    ids, design, bp, _ = assignments(root)
    if folder.name == "crossstudy_u2os_freshdonor":
        ids = ids[ids.has_unused_donor_plate].copy()
        excluded = set()
        for case in (
            "production",
            "nuclear",
            "confirmation_a",
            "confirmation_b",
            "confirmation_c",
            "confirmation_d",
        ):
            reg = json.loads((root / case / "registry.json").read_text())
            excluded.update(
                p["Metadata_Plate"]
                for p in reg["plates"]
                if p["Metadata_Source"] == "source_2"
            )
        design[2] = {
            plate: lab for plate, lab in design[2].items() if plate not in excluded
        }
        for site, groups in design.items():
            design[site] = {
                plate: labs[labs.isin(set(ids.index) | {VEHICLE})]
                for plate, labs in groups.items()
                if labs.isin(ids.index).any()
            }
        folder.mkdir(exist_ok=True)
        if stage == "inputs":
            spec = json.loads((primary / "registry.json").read_text())
            spec["compounds"] = ids.index.tolist()
            spec["plates"] = [
                p for p in spec["plates"] if p["Metadata_Plate"] in design[2]
            ]
            (folder / "registry.json").write_text(json.dumps(spec, indent=2) + "\n")
    if stage == "truth":
        receipt = json.loads((primary / "release.json").read_text())
        # Both endpoints use overlapping outcomes. Their protected receiver data
        # can only be opened once the complete physical-study manifests agree.
        if verified_forecasts(root) != receipt["sha256"]:
            raise ValueError(
                "A required forecast or its manifest changed after release"
            )
    order = ids.index.to_numpy(dtype=str)
    anchor = ids.anchor.to_numpy(bool)
    anchors = set(order[anchor])
    held = set(order[~anchor])
    all_ids = anchors | held
    store = {"ids": order, "anchor": anchor, "features": np.array(FEATURES)}
    exclusions = {}
    jump = {
        r["Metadata_Plate"]: r
        for r in json.loads((source / "jump_profiles.json").read_text())
    }
    broad = {
        r["plate"]: source / r["path"]
        for r in json.loads((source / "broad_manifest.json").read_text())
    }
    eu_archive = root / "euopenscreen/Aggregated_Profiles.zip"
    with zipfile.ZipFile(eu_archive) as z:
        eu = {
            re.search(r"_(B\d{4}_R[1-4])_", n)[1]: n
            for n in z.namelist()
            if "/FMP_U2OS/" in n and n.endswith(".csv")
        }
    for site in (2, 31, 32) if stage == "inputs" else (31, 32):
        labels = design[site]
        if site == 32:
            labels = {p: v for p, v in labels.items() if p in broad}
        rows = []
        if site == 2:
            import pyarrow.parquet as pq

            for plate in sorted(labels):
                path = source / jump[plate]["projection"]
                wells = (
                    pq.read_table(path, columns=["Metadata_Well"])
                    .to_pandas()
                    .Metadata_Well.astype(str)
                )
                lab = labels[plate].reindex(wells)
                xy = pd.DataFrame(layout(wells), index=wells, columns=["u", "v"])
                raw = (
                    pq.read_table(
                        path,
                        columns=["Metadata_Well", *FEATURES],
                        filters=[("Metadata_Well", "in", list(lab.dropna().index))],
                    )
                    .to_pandas()
                    .set_index("Metadata_Well")[FEATURES]
                )
                raw = raw.replace([np.inf, -np.inf], np.nan)
                rows.append((plate, jump[plate]["Metadata_Batch"], lab, xy, raw, None))
        else:
            body = anchors if stage == "inputs" else held
            nuc = all_ids if stage == "inputs" else None

            def load(plate, site=site, labels=labels, body=body, nuc=nuc):
                if site == 31:
                    with zipfile.ZipFile(eu_archive) as z:
                        return (
                            plate,
                            plate.split("_")[1],
                            *external_plate(
                                lambda: z.open(eu[plate]),
                                labels[plate],
                                EU_FEATURES,
                                body,
                                nuc,
                            ),
                        )
                return (
                    plate,
                    bp[plate],
                    *external_plate(
                        lambda: gzip.open(broad[plate], "rb"),
                        labels[plate],
                        FEATURES,
                        body,
                        nuc,
                    ),
                )

            with ThreadPoolExecutor(4) as pool:
                rows = list(pool.map(load, sorted(labels)))
        good = []
        mads = []
        for row in rows:
            plate, _, lab, _, raw, _ = row
            v = raw.loc[lab.reindex(raw.index).eq(VEHICLE)].to_numpy(float)
            if len(v) < 12 or np.isfinite(v).sum(0).min() < 8:
                exclusions[f"{site}/{plate}"] = "Insufficient finite DMSO"
                continue
            mad = np.nanmedian(np.abs(v - np.nanmedian(v, 0)), 0) * 1.4826
            mads.append(mad)
            good.append(row)
        scales = np.asarray(mads)
        scales[scales <= 0] = np.nan
        floor = 0.25 * np.nanmedian(scales, axis=0)
        if not np.isfinite(floor).all():
            raise ValueError(f"No valid vehicle floor at site {site}")
        profiles = []
        positions = []
        nuclei = []
        physical = []
        groups = []
        for plate, batch, lab, xy, raw, nuc in good:
            profiles.append(normalized(raw, lab, xy, floor, order))
            positions.append(
                xy.groupby(lab.to_numpy()).mean().reindex(order).to_numpy()
            )
            if nuc is not None:
                nuclei.append(normalized(nuc, lab, xy, floor[8:], order))
            physical.append(plate)
            groups.append(batch)
        store[f"profile{site}"] = np.array(profiles)
        store[f"coords{site}"] = np.array(positions)
        store[f"plates{site}"] = np.array(physical)
        store[f"batches{site}"] = np.array(groups)
        if nuclei:
            store[f"nuclei{site}"] = np.array(nuclei)
        if (
            stage == "inputs"
            and site != 2
            and np.isfinite(store[f"profile{site}"][:, ~anchor]).any()
        ):
            raise ValueError("Protected U2OS body leaked")
    dest = folder / f"{stage}.npz"
    with dest.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, **store)
    dest.with_suffix(".partial").replace(dest)
    (folder / f"{stage}_exclusions.json").write_text(
        json.dumps(exclusions, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["acquire", "inputs", "release", "truth"])
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    if args.stage == "acquire":
        acquire(args.folder)
    elif args.stage == "release":
        release(args.folder.parent)
    else:
        build(args.folder, args.stage)
