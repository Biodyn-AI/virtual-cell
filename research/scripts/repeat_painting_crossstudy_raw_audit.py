"""Reopen the original full-donor, FMP and Broad wells after both U2OS target banks have been released."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
from repeat_imaging_audit import close, readj
from repeat_painting_eu_raw_readback import drug_profile


def source_labels(root):
    meta = root / "next_u2os_metadata"
    donor = pd.read_csv(meta / "selected_donor_wells.csv.gz", dtype=str)
    all_wells = pd.read_csv(root / "source/well.csv.gz", dtype=str)
    dveh = all_wells[
        (all_wells.Metadata_Source == "source_2")
        & (all_wells.Metadata_JCP2022 == "JCP2022_033924")
    ].assign(parent="DMSO")
    broad = pd.read_csv(meta / "selected_broad_wells.csv.gz", dtype=str)
    assert (
        set(broad.Metadata_cell_id) == {"U2OS"}
        and set(broad.Metadata_pert_timepoint) == {"48"}
        and set(broad.Metadata_pert_dose_micromolar.astype(float)) == {10.0}
    )
    full = pd.read_csv(meta / "wawer_curated_metadata.csv.gz", dtype=str)
    bveh = full[
        (full.Metadata_pert_id == "DMSO") & (full.Metadata_pert_type == "control")
    ].assign(parent="DMSO")
    fm = (
        pd.read_csv(meta / "selected_fmp_treatments.csv.gz", dtype=str)
        .set_index("id")
        .parent_key.to_dict()
    )
    fm["DMSO"] = "DMSO"
    ft = pd.read_csv(
        root
        / "euopenscreen/annotations/2023-05-23_Annotation_Bioactives_U2OS_Corrected.csv",
        dtype=str,
    )
    ft["parent"] = ft.Metadata_EOS.map(fm)
    ft["Metadata_Plate"] = ft.Metadata_Plate + "_" + ft.Metadata_Batch
    cols = ["Metadata_Plate", "Metadata_Well", "parent"]
    groups = {}
    for site, frames in [("2", [donor, dveh]), ("31", [ft]), ("32", [broad, bveh])]:
        df = pd.concat([f[cols] for f in frames]).dropna().drop_duplicates()
        if df.duplicated(cols[:2]).any():
            raise ValueError("Ambiguous parent on a physical well")
        groups[site] = {
            p: g.set_index("Metadata_Well").parent
            for p, g in df.groupby("Metadata_Plate")
        }
    return groups


def positions(wells):
    parts = wells.str.extract(r"^([A-Z]+)([0-9]+)$")
    rows = [
        sum((ord(c) - 64) * 26**i for i, c in enumerate(w[::-1])) - 1 for w in parts[0]
    ]
    xy = np.column_stack([rows, parts[1].astype(int).to_numpy() - 1])
    return 2 * xy / xy.max(0) - 1


def run(root):
    base = root / "crossstudy_u2os"
    names = ("crossstudy_u2os", "crossstudy_u2os_freshdonor")
    if not (base / "release.json").exists() or any(
        not (root / n / "truth.npz").exists() for n in names
    ):
        raise ValueError("Both held outcomes must have been released")
    source = base / "source"
    meta = root / "next_u2os_metadata"
    parents = pd.read_csv(meta / "roster.csv.gz", dtype=str).set_index("parent")
    roles = parents.connectivity.map(
        lambda c: (
            int(
                hashlib.sha256(
                    ("jump-shape-replication-v1/cross-study-u2os/" + c).encode()
                ).hexdigest(),
                16,
            )
            % 3
            == 0
        )
    )
    assert (
        roles.eq(parents.anchor.map({"True": True, "False": False})).all()
        and parents.groupby("connectivity").anchor.nunique().max() == 1
    )
    old_plates = set()
    for n in (
        "production",
        "nuclear",
        "confirmation_a",
        "confirmation_b",
        "confirmation_c",
        "confirmation_d",
    ):
        old_plates.update(
            p["Metadata_Plate"]
            for p in readj(root / n / "registry.json")["plates"]
            if p["Metadata_Source"] == "source_2"
        )
    controls = source_labels(root)
    broad = {x["plate"]: x for x in readj(source / "broad_manifest.json")}
    donor = {x["Metadata_Plate"]: x for x in readj(source / "jump_profiles.json")}
    archive = root / "euopenscreen/Aggregated_Profiles.zip"
    with archive.open("rb") as f:
        assert (
            hashlib.file_digest(f, "md5").hexdigest()
            == "2bfcec01b0801c777df395eb808a6940"
        )
    with zipfile.ZipFile(archive) as z:
        fmp = {
            re.search(r"_(B[0-9]+_R[1-4])_", n)[1]: n
            for n in z.namelist()
            if "/FMP_U2OS/" in n and n.endswith(".csv")
        }
    summary = {}
    with ExitStack() as context:
        ins = {
            n: context.enter_context(np.load(root / n / "inputs.npz")) for n in names
        }
        tr = {n: context.enter_context(np.load(root / n / "truth.npz")) for n in names}
        features = ins[names[0]]["features"].tolist()
        for site in ("2", "31", "32"):
            fields = (
                [v.replace("Nuclei_", "Nuc_") for v in features]
                if site == "31"
                else features
            )
            plates = ins[names[0]]["plates" + site]

            def read(plate):
                if site == "31":
                    with zipfile.ZipFile(archive) as z, z.open(fmp[plate]) as f:
                        df = pd.read_csv(f, usecols=["Metadata_Well", *fields])
                elif site == "32":
                    record = broad[plate]
                    file = source / record["path"]
                    with file.open("rb") as f:
                        assert (
                            hashlib.file_digest(f, "md5").hexdigest() == record["md5"]
                        )
                    df = pd.read_csv(file, usecols=["Metadata_Well", *fields])
                else:
                    record = donor[plate]
                    file = source / record["projection"]
                    with file.open("rb") as f:
                        assert (
                            hashlib.file_digest(f, "sha256").hexdigest()
                            == record["sha256"]
                        )
                    df = pd.read_parquet(file, columns=["Metadata_Well", *fields])
                df = df.set_index("Metadata_Well")
                assert df.index.is_unique
                lab = controls[site][plate].reindex(df.index).to_numpy()
                val = df[fields].replace([np.inf, -np.inf], np.nan).to_numpy(float)
                cv = val[lab == "DMSO"]
                assert len(cv) >= 12 and np.isfinite(cv).sum(0).min() >= 8
                mad = 1.4826 * np.nanmedian(np.abs(cv - np.nanmedian(cv, 0)), 0)
                return plate, (val, positions(df.index), lab, mad)

            with ThreadPoolExecutor(max_workers=4) as pool:
                wells = dict(pool.map(read, plates))
            for n in names:
                inp = ins[n]
                truth = tr[n]
                key = n + "/" + site
                ids = inp["ids"]
                anc = inp["anchor"]
                incoming = inp["plates" + site]
                np.testing.assert_array_equal(roles.loc[ids].to_numpy(), anc)
                np.testing.assert_array_equal(ids, truth["ids"])
                if n.endswith("freshdonor"):
                    assert parents.loc[ids].has_unused_donor_plate.eq("True").all()
                    if site == "2":
                        assert not set(incoming) & old_plates
                if site != "2":
                    np.testing.assert_array_equal(truth["plates" + site], incoming)
                scale = np.array([wells[p][3] for p in incoming])
                floor = 0.25 * np.nanmedian(np.where(scale > 0, scale, np.nan), 0)
                stored = inp["profile" + site]
                coords = inp["coords" + site]
                if site != "2":
                    held = truth["profile" + site]
                    nuc = inp["nuclei" + site]
                    assert (
                        not np.isfinite(stored[:, ~anc]).any()
                        and not np.isfinite(held[:, anc]).any()
                    )
                for j, p in enumerate(incoming):
                    val, xy, lab, _ = wells[p]
                    actual = drug_profile(val, xy, lab, floor, ids)
                    shape = (
                        pd.DataFrame(xy, index=lab)
                        .groupby(level=0)
                        .mean()
                        .reindex(ids)
                        .to_numpy()
                    )
                    close(coords[j], shape)
                    if site == "2":
                        close(stored[j], actual)
                    else:
                        close(stored[j, anc], actual[anc])
                        close(held[j, ~anc], actual[~anc])
                        close(nuc[j], actual[:, 8:])
                summary[key] = dict(
                    physical_plates=len(incoming),
                    registered_chemical_ids=len(ids),
                    projected_wells=sum(len(wells[p][0]) for p in incoming),
                    previous_donor_plates_used=len(set(incoming) & old_plates)
                    if site == "2"
                    else None,
                )
    return dict(
        raw_profiles_checked=summary,
        broad_source_availability=readj(source / "broad_availability.json"),
        site_time_and_dose={
            "2": "U2OS 48 h 10 uM",
            "31": "U2OS 24 h 10 uM",
            "32": "U2OS 48 h 10 uM",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("painting", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.painting), indent=2, allow_nan=False) + "\n")
