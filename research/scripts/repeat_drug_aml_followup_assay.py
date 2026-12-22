"""Build and audit the blinded patient drug-assay roster in Oslo and Heidelberg."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_drug_aml_assay import allowed_slots
from repeat_drug_aml_followup_registry import passing_primary_plates
from repeat_drug_data import digest, write_json
from repeat_drug_tabicl_data import encode


def primary_roster(wells, controls, chemicals):
    good = passing_primary_plates(
        wells[(wells.diagnosis == "AML") & (wells.concentration > 0)], controls
    )
    if not (good.Unit == "μM").all():
        raise ValueError("Primary Heidelberg concentration units changed")
    good["drug"] = good.Drug.map(chemicals)
    series = (
        good.dropna(subset=["drug"])
        .groupby(["patientID", "sampleID", "Drug", "drug"])
        .concentration.agg(lambda x: sorted(set(x)))
        .reset_index()
    )
    series = series[series.concentration.map(len) == 5].copy()
    counts = series.groupby(["patientID", "sampleID"]).drug.nunique().reset_index()
    chosen = counts.sort_values(
        ["patientID", "drug", "sampleID"], ascending=[True, False, True]
    ).drop_duplicates("patientID")
    kept = series.merge(chosen[["patientID", "sampleID"]], validate="many_to_one")
    kept["lab"] = "Heidelberg primary"
    return kept.rename(
        columns={
            "patientID": "patient",
            "sampleID": "specimen",
            "Drug": "source_drug",
            "concentration": "dose",
        }
    )


def roster(folder):
    source = folder / "source"
    registered = json.loads((folder / "metadata_summary.json").read_text())
    if digest(folder / "metadata_curves.jsonl.gz") != registered["curve_roster_sha256"]:
        raise ValueError("Metadata roster changed")
    verified = json.loads((folder / "chemistry_verified.json").read_text())
    rows = pd.read_json(folder / "metadata_curves.jsonl.gz", lines=True)
    wells = pd.read_csv(source / "heidelberg_primary_chemistry.csv").merge(
        pd.read_csv(source / "heidelberg_primary_entities.csv"),
        on="patientID",
        validate="many_to_one",
    )
    controls = pd.read_csv(source / "heidelberg_controls_QC.csv")
    mapping = {
        k: v
        for k, v in verified["mappings"]["Heidelberg primary"].items()
        if v in verified["eligible_keys"]
    }
    primary = primary_roster(wells, controls, mapping)
    frame = (
        pd.concat([rows[rows.lab != "Heidelberg primary"], primary], ignore_index=True)
        .sort_values(["lab", "patient", "drug"])
        .reset_index(drop=True)
    )
    if (
        frame.duplicated(["lab", "patient", "drug"]).any()
        or not (frame.dose.map(len) == 5).all()
    ):
        raise ValueError("Unexpected curve registry or ambiguous donor")
    frame["training"] = False
    for lab, group in frame.groupby("lab"):
        donors = sorted(
            set(group.patient),
            key=lambda patient: hashlib.sha256(
                f"aml-dose-v1/{lab}/{patient}".encode()
            ).digest(),
        )
        frame.loc[
            (frame.lab == lab)
            & frame.patient.isin(donors[: math.ceil(len(donors) / 5)]),
            "training",
        ] = True
    folder.joinpath("patient_roster.jsonl").write_text(
        frame.to_json(orient="records", lines=True, double_precision=15)
    )
    report = {}
    for (lab, training), group in frame.groupby(["lab", "training"]):
        report.setdefault(lab, {})["calibration" if training else "held"] = {
            "patients": group.patient.nunique(),
            "compounds": group.drug.nunique(),
            "curves": len(group),
        }
    write_json(
        folder / "patient_roster_seal.json",
        {
            "sources": registered["source_digests"],
            "cohorts": report,
            "metadata": digest(folder / "metadata_curves.jsonl.gz"),
            "roster": digest(folder / "patient_roster.jsonl"),
            "control_flags": digest(source / "heidelberg_controls_QC.csv"),
        },
    )


def drug_key(lab, patient, sample, agent, concentration):
    # The R exporter, source JSON and the original molar CSV use different printed precision.
    return (
        lab,
        str(patient),
        str(sample),
        str(agent),
        float(format(float(concentration), ".10g")),
    )


def allowed_keys(frame, truth):
    selected = {}
    for i, r in frame.iterrows():
        for slot in allowed_slots(r.training, truth):
            key = drug_key(r.lab, r.patient, r.specimen, r.source_drug, r.dose[slot])
            if key in selected:
                raise ValueError("Duplicate requested experiment")
            selected[key] = (i, slot)
    return selected


# RData must be deserialized as a whole; lookup the response only at explicitly authorized physical rows.
READ_GERMAN_WELLS = """
args <- commandArgs(TRUE)
env <- new.env()
invisible(load(args[1], envir=env))
selected <- read.csv(args[2])
stopifnot(all(selected$row_id >= 1), all(selected$row_id <= nrow(env$screenData)), !anyDuplicated(selected$row_id))
write.csv(data.frame(row_id=selected$row_id, normalized=env$screenData$normVal[selected$row_id]),args[3],row.names=FALSE)
"""


def add_history(local, historical):
    keep = historical["training"] & np.isin(
        historical["drug"], np.unique(local["drug"])
    )
    selected = {k: historical[k][keep] for k in local}
    selected["registry_index"] = np.full(int(keep.sum()), -1, dtype=int)
    if not np.isfinite(selected["target_train"]).all():
        raise ValueError("Historical calibration labels missing")
    return {k: np.concatenate([selected[k], v]) for k, v in local.items()}


def assay(folder, truth=False, history=None):
    if (
        not (folder / "frozen_plan.md").is_file()
        or not (folder / "selected_procedure.json").is_file()
    ):
        raise ValueError(
            "Register the external candidate and endpoint before reading measured wells"
        )
    seal = json.loads((folder / "patient_roster_seal.json").read_text())
    source = folder / "source"
    if (
        digest(folder / "patient_roster.jsonl") != seal["roster"]
        or any(digest(source / k) != v for k, v in seal["sources"].items())
        or digest(source / "heidelberg_controls_QC.csv") != seal["control_flags"]
    ):
        raise ValueError("Public inputs differ from frozen registry")
    if truth:
        frozen = json.loads((folder / "followup_forecast_seal.json").read_text())
        if digest(folder / "followup_forecasts.npz") != frozen["forecasts"]:
            raise ValueError(
                "All external numeric predictions must be sealed before held centers"
            )
    frame = pd.read_json(
        folder / "patient_roster.jsonl",
        lines=True,
        dtype={"patient": str, "specimen": str},
    )
    wanted = allowed_keys(frame, truth)
    values = {}
    with (source / "Oslo_raw_and_fits.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = drug_key(
                "Oslo",
                row["Patient.num"],
                row["Patient.ID"],
                row["drug"],
                float(row["dose"]) * 1e6,
            )
            if key in wanted and row["y_true"] not in ("", "NA", "NaN"):
                values.setdefault(wanted[key], []).append(
                    1 - float(row["y_true"]) / 100
                )
    for lab, name, filename in [
        ("Heidelberg primary", "primary", "SMARTrial_data.RData"),
        ("Heidelberg validation", "validation", "Validation_data.RData"),
    ]:
        measured = pd.read_csv(source / f"heidelberg_{name}_chemistry.csv")
        measured["row_id"] = np.arange(len(measured)) + 1
        if name == "primary":
            measured = passing_primary_plates(
                measured[measured.concentration > 0],
                pd.read_csv(source / "heidelberg_controls_QC.csv"),
            )
            identifiers = zip(
                measured.patientID,
                measured.sampleID,
                measured.Drug,
                measured.concentration,
                strict=True,
            )
        else:
            measured = measured[
                (measured.wellType == "single")
                & (measured.Drug2 == "DMSO")
                & (measured.Concentration2 == 0)
                & (measured.Concentration1 > 0)
            ]
            identifiers = zip(
                measured.patID,
                measured.patID,
                measured.Drug1,
                0.001 * measured.Concentration1,
                strict=True,
            )
        authorized = {}
        for idx, fields in zip(measured.row_id, identifiers, strict=True):
            key = drug_key(lab, *fields)
            if key in wanted:
                authorized[idx] = wanted[key]
        if not authorized:
            raise ValueError(f"No eligible wells for {lab}")
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            inp, out = [Path(temp) / f for f in ("indices.csv", "measured.csv")]
            pd.DataFrame({"row_id": list(authorized)}).to_csv(inp, index=False)
            subprocess.run(
                [
                    "Rscript",
                    "-e",
                    READ_GERMAN_WELLS,
                    str(source / filename),
                    str(inp),
                    str(out),
                ],
                check=True,
            )
            raw = pd.read_csv(out)
            if set(raw.row_id) != authorized.keys() or not raw.row_id.is_unique:
                raise ValueError("Authorized physical row indices changed")
            for i, v in zip(raw.row_id, raw.normalized, strict=True):
                values.setdefault(authorized[i], []).append(v)
    measured = np.full((len(frame), 5), np.nan)
    for (i, s), replicates in values.items():
        finite = np.asarray(replicates)
        finite = finite[np.isfinite(finite)]
        if len(finite):
            measured[i, s] = np.median(finite)
    tr = frame.training.to_numpy()
    outer = [0, 1, 3, 4]
    if truth:
        if np.isfinite(measured[tr]).any() or np.isfinite(measured[:, outer]).any():
            raise ValueError("Unexpected held-source fields")
        with np.load(folder / "native.npz") as native:
            indices = native["registry_index"][~native["training"]]
        np.savez_compressed(
            folder / "truth.npz", actual=measured[indices, 2], registry_index=indices
        )
        return
    if np.isfinite(measured[~tr, 2]).any():
        raise ValueError("Held center entered model inputs")
    good = np.isfinite(measured[:, outer]).all(axis=1) & (
        ~tr | np.isfinite(measured[:, 2])
    )
    rows = frame[good]
    native = {
        "site": rows.lab.to_numpy(dtype=str),
        "family": (rows.lab.str.split().str[0] + "/" + rows.patient).to_numpy(
            dtype=str
        ),
        "drug": rows.drug.to_numpy(dtype=str),
        "training": tr[good],
        "concentrations_log10": np.log10(np.stack(rows.dose)),
        "target_train": measured[good, 2],
        "neighbors": measured[good][:, outer],
        "registry_index": np.flatnonzero(good),
    }
    if history is None:
        raise ValueError("The registered history bank is required to generate inputs")
    archive_path = history / "native.npz"
    expected = json.loads((history / "input_seal.json").read_text())["native"]
    if digest(archive_path) != expected:
        raise ValueError("Historical calibration archive changed")
    np.savez_compressed(folder / "local_native.npz", **native)
    np.savez_compressed(folder / "local_inputs.npz", **encode(native))
    with np.load(archive_path) as archive:
        native = add_history(native, archive)
    np.savez_compressed(folder / "native.npz", **native)
    np.savez_compressed(folder / "inputs.npz", **encode(native))
    write_json(
        folder / "input_seal.json",
        {
            "native": digest(folder / "native.npz"),
            "inputs": digest(folder / "inputs.npz"),
            "patient_roster": seal["roster"],
            "historical_archive": expected,
            "history_rows": int((native["registry_index"] < 0).sum()),
            "local_native": digest(folder / "local_native.npz"),
            "local_inputs": digest(folder / "local_inputs.npz"),
            "selected": digest(folder / "selected_procedure.json"),
            "excluded_unavailable_inputs": int((~good).sum()),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("stage", choices=["roster", "mask", "truth"])
    parser.add_argument("--history", type=Path)
    opt = parser.parse_args()
    if opt.stage == "roster":
        roster(opt.folder)
    else:
        assay(opt.folder, opt.stage == "truth", opt.history)
