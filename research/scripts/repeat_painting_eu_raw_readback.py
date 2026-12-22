"""Reconstruct the numerical inputs and scored EU profiles from the publisher's physical well archive."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from repeat_imaging_audit import close, readj


def drug_profile(values, coords, labels, floor, ids):
    vehicle = labels == "DMSO"
    cv = values[vehicle]
    center = np.nanmedian(cv, 0)
    scale = np.maximum.reduce(
        [
            floor,
            1.4826 * np.nanmedian(np.abs(cv - center), 0),
            0.2 * np.nanstd(cv, 0),
            1e-8 * np.maximum(1, np.abs(center)),
        ]
    )
    z = (values - center) / scale
    x, y = coords.T
    design = np.column_stack([x, y, x * y, x * x, y * y])
    design -= design[vehicle].mean(0)
    controls = design[vehicle]
    offset = np.linalg.solve(
        controls.T @ controls + 4 * np.eye(5),
        controls.T @ np.nan_to_num(np.clip(z[vehicle], -3, 3)),
    )
    return (
        pd.DataFrame(z - design @ offset, index=labels)
        .groupby(level=0)
        .mean()
        .reindex(ids)
        .to_numpy()
    )


def verify(root):
    primary = root / "euopenscreen"
    secondary = root / "euopenscreen_plate"
    # This independent reader opens all measured wells, including held cell bodies.
    # Require both already released official truth arrays before opening the raw archive.
    if not all((p / "truth.npz").is_file() for p in (primary, secondary)):
        raise ValueError("Both held outcome banks must have been released")
    archive = primary / "Aggregated_Profiles.zip"
    manifest = readj(primary / "record.json")["files"]
    (md5,) = [
        x["checksum"].split(":")[-1] for x in manifest if x["key"] == archive.name
    ]
    with archive.open("rb") as f:
        actual = hashlib.file_digest(f, "md5").hexdigest()
    if md5 != actual:
        raise ValueError("Publisher archive MD5 differs")
    output = {}
    registry = readj(primary / "registry.json")
    with (
        np.load(primary / "inputs.npz") as inputs,
        np.load(primary / "truth.npz") as truth,
        np.load(secondary / "inputs.npz") as block,
        np.load(secondary / "truth.npz") as block_truth,
        zipfile.ZipFile(archive) as source,
    ):
        ids = inputs["ids"]
        anchor = inputs["anchor"]
        for bank in (truth, block, block_truth):
            np.testing.assert_array_equal(bank["ids"], ids)
            np.testing.assert_array_equal(bank["anchor"], anchor)
        features = [v.replace("Nuclei_", "Nuc_") for v in inputs["features"]]
        for site, name in ((21, "FMP"), (22, "IMTM"), (23, "MEDINA"), (24, "USC")):
            s = str(site)
            pattern = (
                "*Annotation_Bioactives_HepG2.csv"
                if site == 21
                else "*" + name + "_HepG2.csv"
            )
            (annotation,) = list((primary / "annotations").glob(pattern))
            info = (
                pd.read_csv(annotation, dtype=str, keep_default_na=False)
                .set_index(
                    ["Metadata_Plate", "Metadata_Batch", "Metadata_Well"],
                    verify_integrity=True,
                )
                .Metadata_EOS
            )
            lookup = {
                r["Metadata_Plate"]: r
                for r in registry["plates"]
                if r["Metadata_Source"] == "source_" + s
            }
            plates = inputs["plates" + s]
            physical = []
            mads = []
            controls = []
            for plate in plates:
                row = lookup[plate]
                with source.open(row["member"]) as f:
                    measure = pd.read_csv(
                        f, usecols=["Metadata_Well", *features]
                    ).set_index("Metadata_Well")
                if not measure.index.is_unique:
                    raise ValueError("Duplicate raw physical well")
                targets = info.loc[row["library"], row["replicate"]].reindex(
                    measure.index
                )
                if targets.isna().any():
                    raise ValueError("Unassigned raw physical well")
                rc = measure.index.str.extract(r"^([A-Z]+)([0-9]+)$")
                row_index = [
                    sum((ord(c) - 64) * 26**i for i, c in enumerate(w[::-1])) - 1
                    for w in rc[0]
                ]
                xy = np.column_stack([row_index, rc[1].astype(int).to_numpy() - 1])
                xy = 2 * xy / xy.max(0) - 1
                values = (
                    measure[features].replace([np.inf, -np.inf], np.nan).to_numpy(float)
                )
                cv = values[targets.to_numpy() == "DMSO"]
                center = np.nanmedian(cv, axis=0)
                assert len(cv) >= 12 and np.isfinite(cv).sum(0).min() >= 8
                controls.append(len(cv))
                mads.append(1.4826 * np.nanmedian(np.abs(cv - center), axis=0))
                physical.append((values, xy, targets.to_numpy()))
            scale = np.array(mads)
            floor = 0.25 * np.nanmedian(np.where(scale > 0, scale, np.nan), axis=0)
            reference = inputs["profile" + s]
            coords = inputs["coords" + s]
            bs = block["profile" + s]
            nuc = None
            if site != 21:
                held = truth["profile" + s]
                nuc = inputs["nuclei" + s]
                bheld = block_truth["profile" + s]
                bn = block["nuclei" + s]
                bc = block["coords" + s]
                assert (
                    not np.isfinite(reference[:, ~anchor]).any()
                    and not np.isfinite(held[:, anchor]).any()
                )
            for i, (values, xy, labels) in enumerate(physical):
                val = drug_profile(values, xy, labels, floor, ids)
                position = (
                    pd.DataFrame(xy, index=labels)
                    .groupby(level=0)
                    .mean()
                    .reindex(ids)
                    .to_numpy()
                )
                close(coords[i], position)
                if site == 21:
                    close(reference[i], val)
                    close(bs[i], val)
                    continue
                close(reference[i, anchor], val[anchor])
                close(held[i, ~anchor], val[~anchor])
                close(nuc[i], val[:, 8:])
                r4 = inputs["batches" + s][i] == "R4"
                allowed = ~anchor if r4 else anchor
                close(bs[i], np.where((allowed & anchor)[:, None], val, np.nan))
                close(bheld[i], np.where((allowed & ~anchor)[:, None], val, np.nan))
                close(bn[i], np.where(allowed[:, None], val[:, 8:], np.nan))
                close(bc[i], np.where(allowed[:, None], position, np.nan))
            output[name] = dict(
                physical_plates=len(plates),
                projected_wells=sum(len(v[0]) for v in physical),
                minimum_vehicle_wells=min(controls),
                maximum_vehicle_wells=max(controls),
                matched_raw_input_and_target_in_both_layouts=True,
            )
    return dict(publisher_md5=md5, sites=output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("painting", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(verify(a.painting), indent=2, allow_nan=False) + "\n"
    )
