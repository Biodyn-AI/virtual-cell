"""Audit the Norwegian and German primary AML assay metadata without exporting response columns."""

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd
from repeat_drug_data import digest, write_json

R_METADATA = """
folder <- commandArgs(TRUE)[1]
primary <- new.env()
invisible(load(file.path(folder,"SMARTrial_data.RData"), envir=primary))
write.csv(primary$screenData[c("wellID","batch","plateID","patientID","sampleID","Drug","concentration","Unit","concIndex")],file.path(folder,"heidelberg_primary_chemistry.csv"),row.names=FALSE)
write.csv(unique(primary$screenData[c("sampleID","plateID","plate_above_0.3sdev")]),file.path(folder,"heidelberg_controls_QC.csv"),row.names=FALSE)
write.csv(primary$df_invivo[c("patientID","diagnosis")],file.path(folder,"heidelberg_primary_entities.csv"),row.names=FALSE)
late <- new.env()
invisible(load(file.path(folder,"Validation_data.RData"), envir=late))
stopifnot(all(late$patMeta_Validation$diagnosis=="AML"))
write.csv(late$screenData[c("wellID","Drug1","Concentration1","Drug2","Concentration2","name","wellType","patID")],file.path(folder,"heidelberg_validation_chemistry.csv"),row.names=FALSE)
"""


def passing_primary_plates(wells, controls):
    joined = wells.merge(
        controls, on=["sampleID", "plateID"], how="left", validate="many_to_one"
    )
    flag = joined["plate_above_0.3sdev"]
    if flag.isna().any() or not flag.isin([True, False]).all():
        raise ValueError("Unknown control quality for a physical plate")
    return joined[~flag].copy()


def physical_grid_audit(folder):
    source = folder / "source"
    measures = pd.read_csv(source / "heidelberg_primary_chemistry.csv").merge(
        pd.read_csv(source / "heidelberg_primary_entities.csv"),
        on="patientID",
        validate="many_to_one",
    )
    controls = pd.read_csv(source / "heidelberg_controls_QC.csv")
    complete = passing_primary_plates(
        measures[(measures.diagnosis == "AML") & (measures.concentration > 0)], controls
    )
    mapping = json.loads((folder / "chemistry_verified.json").read_text())
    complete["drug"] = complete.Drug.map(mapping["mappings"]["Heidelberg primary"])
    complete = complete[complete.drug.isin(mapping["eligible_keys"])]
    pairs = complete.groupby(["patientID", "sampleID", "drug"]).concentration.nunique()
    covered = (
        pairs[pairs >= 5]
        .reset_index()
        .groupby(["patientID", "sampleID"])
        .drug.nunique()
        .reset_index()
    )
    best = covered.sort_values(
        ["patientID", "drug", "sampleID"], ascending=[True, False, True]
    ).drop_duplicates("patientID")
    kept = (
        pairs[pairs >= 5]
        .reset_index()
        .merge(best[["patientID", "sampleID"]], validate="many_to_one")
    )
    metadata = pd.read_json(folder / "metadata_curves.jsonl.gz", lines=True)
    metadata["center"] = metadata.dose.map(lambda grid: grid[len(grid) // 2])
    panels = metadata.groupby(["lab", "drug"]).center.agg(
        lambda values: sorted(set(values))
    )
    oslo = panels.loc["Oslo"]
    grid_comparison = {}
    for lab in ("Heidelberg primary", "Heidelberg validation"):
        shared = panels.loc[lab]
        matched = [
            drug
            for drug, values in shared.items()
            if any(abs(x - y) <= 0.05 * y for x in values for y in oslo[drug])
        ]
        grid_comparison[lab] = {
            "shared_chemicals": len(shared),
            "center_within_5pct_of_oslo": matched,
            "center_values_uM": sorted({v for values in shared for v in values}),
        }
    write_json(
        folder / "physical_grid_audit.json",
        {
            "control_status_sha256": digest(source / "heidelberg_controls_QC.csv"),
            "primary_after_control_qc": {
                "patients": kept.patientID.nunique(),
                "chemicals": kept.drug.nunique(),
                "curves": len(kept),
            },
            "oslo_center_uM": sorted({v for values in oslo for v in values}),
            "german_grids": grid_comparison,
            "german_cohort_patient_labels_in_common": len(
                set(metadata[metadata.lab == "Heidelberg primary"].patient)
                & set(metadata[metadata.lab == "Heidelberg validation"].patient)
            ),
        },
    )


def registry(folder, earlier):
    source = folder / "source"
    subprocess.run(["Rscript", "-e", R_METADATA, str(source)], check=True)
    lib = pd.read_excel(source / "Oslo_Selleck_library.xlsx")
    oslo = pd.read_csv(
        source / "Oslo_raw_and_fits.csv",
        usecols=["dose", "Patient.ID", "Patient.num", "drug"],
    )
    if set(lib["Item Name"]) != set(oslo.drug) or not lib["Item Name"].is_unique:
        raise ValueError("Norwegian vendor entries disagree with raw series")
    main = pd.read_csv(source / "heidelberg_primary_chemistry.csv").merge(
        pd.read_csv(source / "heidelberg_primary_entities.csv"),
        on="patientID",
        validate="many_to_one",
    )
    main = main[(main.diagnosis == "AML") & (main.concentration > 0)]
    if not (main.Unit == "μM").all():
        raise ValueError("German discovery units changed")
    validation = pd.read_csv(source / "heidelberg_validation_chemistry.csv")
    validation = validation[
        (validation.wellType == "single")
        & (validation.Drug2 == "DMSO")
        & (validation.Concentration2 == 0)
        & (validation.Concentration1 > 0)
    ]
    lookup = {}
    for file in (source / "pubchem").glob("*.json"):
        entry = json.loads(file.read_text())
        if len(entry["properties"]) == 1:
            lookup[entry["query"]] = entry["properties"][0]["InChIKey"]
    mappings = {
        "Oslo": {
            r["Item Name"]: lookup.get(str(r["CAS ID"])) for _, r in lib.iterrows()
        },
        "Heidelberg primary": {n: lookup.get(n) for n in main.Drug.unique()},
        "Heidelberg validation": {n: lookup.get(n) for n in validation.Drug1.unique()},
    }
    for mapping in mappings.values():
        bounded = pd.Series(mapping).dropna()
        for name in bounded[bounded.duplicated(keep=False)].index:
            mapping[name] = None
    nor = set(mappings["Oslo"].values()) - {None}
    shared = nor & (
        (
            set(mappings["Heidelberg primary"].values())
            | set(mappings["Heidelberg validation"].values())
        )
        - {None}
    )
    pieces = []
    report = {}
    for lab, table, patient, sample, drug, conc, conversion in [
        ("Oslo", oslo, "Patient.num", "Patient.ID", "drug", "dose", 1e6),
        (
            "Heidelberg primary",
            main,
            "patientID",
            "sampleID",
            "Drug",
            "concentration",
            1.0,
        ),
        (
            "Heidelberg validation",
            validation,
            "patID",
            "patID",
            "Drug1",
            "Concentration1",
            0.001,
        ),
    ]:
        row = pd.DataFrame(
            {
                "patient": table[patient].astype(str),
                "specimen": table[sample].astype(str),
                "source_drug": table[drug],
                "dose": table[conc] * conversion,
                "lab": lab,
            }
        )
        row["drug"] = row.source_drug.map(mappings[lab])
        row = row[row.drug.isin(shared)]
        groups = (
            row.groupby(["patient", "specimen", "drug", "source_drug", "lab"])
            .dose.agg(lambda v: tuple(sorted(set(v))))
            .reset_index()
        )
        complete = groups[groups.dose.map(len) >= 5]
        counts = complete.groupby(["patient", "specimen"]).drug.nunique().reset_index()
        chosen = counts.sort_values(
            ["patient", "drug", "specimen"], ascending=[True, False, True]
        ).drop_duplicates("patient")
        keep = complete.merge(
            chosen[["patient", "specimen"]],
            on=["patient", "specimen"],
            validate="many_to_one",
        )
        if keep.duplicated(["patient", "drug"]).any():
            raise ValueError("An AML patient or agent occurs twice")
        pieces.append(keep)
        report[lab] = {
            "eligible_curve_records": len(complete),
            "original_specimens": complete.specimen.nunique(),
            "unique_donors": keep.patient.nunique(),
            "retained_curves": len(keep),
            "full_structure_keys": keep.drug.nunique(),
            "release_drugs_without_unique_structure": [
                k for k, v in mappings[lab].items() if v is None
            ],
        }
    all_rows = pd.concat(pieces).sort_values(["lab", "patient", "drug"])
    all_rows.to_json(
        folder / "metadata_curves.jsonl.gz",
        orient="records",
        lines=True,
        compression="gzip",
    )
    old = set(json.loads((earlier / "chemistry.json").read_text())["common_eligible"])
    write_json(
        folder / "chemistry_verified.json",
        {
            "mappings": mappings,
            "eligible_keys": sorted(shared),
            "also_in_prior_primary_cohort": sorted(old & shared),
        },
    )
    write_json(
        folder / "metadata_summary.json",
        {
            "cohorts": report,
            "unique_chemicals": len(shared),
            "also_in_prior_primary_cohort": len(shared & old),
            "source_digests": {
                p.name: digest(p)
                for p in [
                    source / "SMARTrial_data.RData",
                    source / "Validation_data.RData",
                    source / "Oslo_raw_and_fits.csv",
                    source / "Oslo_Selleck_library.xlsx",
                    source / "heidelberg_protocol.pdf",
                ]
            },
            "chemistry_sha256": digest(folder / "chemistry_verified.json"),
            "curve_roster_sha256": digest(folder / "metadata_curves.jsonl.gz"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("earlier", type=Path)
    p.add_argument("--grid-and-controls-only", action="store_true")
    opt = p.parse_args()
    if opt.grid_and_controls_only:
        physical_grid_audit(opt.folder)
    else:
        registry(opt.folder, opt.earlier)
        physical_grid_audit(opt.folder)
