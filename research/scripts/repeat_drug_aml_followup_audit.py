"""Independently join a donor for every external compound to its original physical wells."""

import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_drug_data import digest, write_json

# This second join uses biological identifiers directly inside R, independent of the
# positional numeric whitelist in the forecasting adapter. No excluded response is exported.
R_JOIN = """
a <- commandArgs(TRUE)
env <- new.env();invisible(load(a[1],envir=env));s <- env$screenData
req <- read.csv(a[2],stringsAsFactors=FALSE);req$id <- as.character(req$id)
if(a[4]=="primary"){
 idx <- which(!s$plate_above_0.3sdev & s$diagnosis=="AML" & s$concentration>0)
 observed <- data.frame(id=as.character(s$sampleID[idx]),drug=as.character(s$Drug[idx]),logdose=round(log10(s$concentration[idx]),8), original=idx)
} else {
 idx <- which(s$wellType=="single" & s$Drug2=="DMSO" & s$Concentration2==0 & s$Concentration1>0)
 observed <- data.frame(id=as.character(s$patID[idx]),drug=as.character(s$Drug1[idx]),logdose=round(log10(s$Concentration1[idx]/1000),8), original=idx)
}
selected <- merge(req,observed,by=c("id","drug","logdose"))
stopifnot(all(req$check_id %in% selected$check_id));selected$value <- s$normVal[selected$original]
write.csv(selected[c("check_id","value")],a[3],row.names=FALSE)
"""


def audit(folder, centers=False):
    with np.load(folder / "local_native.npz") as z:
        native = dict(z)
    observed = {}
    roster = pd.read_json(
        folder / "patient_roster.jsonl",
        lines=True,
        dtype={"patient": str, "specimen": str},
    )
    truth = {}
    if centers:
        seal = json.loads((folder / "followup_forecast_seal.json").read_text())
        if digest(folder / "followup_forecasts.npz") != seal["forecasts"]:
            raise ValueError("Forecast freeze changed")
        with np.load(folder / "truth.npz") as z:
            truth = dict(zip(z["registry_index"], z["actual"], strict=True))
    checks = []
    for (lab, agent), series in roster[~roster.training].groupby(["lab", "drug"]):
        ranked = sorted(
            series.index,
            key=lambda i: hashlib.sha256(
                ("independent-aml-wells/" + roster.loc[i, "patient"]).encode()
            ).digest(),
        )
        i = next(
            j
            for j in ranked
            if j in set(native["registry_index"])
            and (not centers or np.isfinite(truth[j]))
        )
        r = roster.loc[i]
        row = np.flatnonzero(native["registry_index"] == i).item()
        expected = dict(zip([0, 1, 3, 4], native["neighbors"][row], strict=True))
        if centers:
            expected[2] = truth[i]
        for slot, estimate in expected.items():
            checks.append(
                {
                    "lab": lab,
                    "id": r.specimen,
                    "patient": r.patient,
                    "drug": r.source_drug,
                    "structural_key": agent,
                    "dose": r.dose[slot],
                    "logdose": round(np.log10(r.dose[slot]), 8),
                    "expected": estimate,
                    "check_id": len(checks),
                }
            )
    check = pd.DataFrame(checks)
    source = folder / "source"
    lookup = {
        (r.patient, r.id, r.drug, r.logdose): r.check_id
        for r in check[check.lab == "Oslo"].itertuples()
    }
    with (source / "Oslo_raw_and_fits.csv").open() as stream:
        reader = csv.reader(stream)
        names = next(reader)
        p, s, d, c, v = [
            names.index(k)
            for k in ["Patient.num", "Patient.ID", "drug", "dose", "y_true"]
        ]
        for row in reader:
            index = lookup.get(
                (row[p], row[s], row[d], round(np.log10(float(row[c])) + 6, 8))
            )
            if index is not None and row[v] not in ("", "NA", "NaN"):
                observed.setdefault(index, []).append((100 - float(row[v])) / 100)
    for lab, filename, cohort in [
        ("Heidelberg primary", "SMARTrial_data.RData", "primary"),
        ("Heidelberg validation", "Validation_data.RData", "validation"),
    ]:
        selected = check[check.lab == lab]
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            req, out = [Path(temp) / p for p in ("request.csv", "physical.csv")]
            selected[["id", "drug", "logdose", "check_id"]].to_csv(req, index=False)
            subprocess.run(
                [
                    "Rscript",
                    "-e",
                    R_JOIN,
                    str(source / filename),
                    str(req),
                    str(out),
                    cohort,
                ],
                check=True,
            )
            for i, value in pd.read_csv(out).itertuples(index=False):
                observed.setdefault(i, []).append(value)
    if len(observed) != len(check):
        raise ValueError("Raw verification check unavailable")
    med = np.array([np.nanmedian(observed[i]) for i in check.check_id])
    err = np.abs(med - check.expected)
    if not np.isfinite(err).all() or err.max() > 2e-8:
        raise ValueError(f"Separate raw join differs by {err.max()}")
    out = {}
    for lab, series in check.groupby("lab"):
        out[lab] = {
            "compounds": series.structural_key.nunique(),
            "physical_measures": len(series),
            "max_discrepancy": float(err[series.index].max()),
            "duplicated_observations_in_audit_sample": sum(
                len(observed[i]) > 1 for i in series.check_id
            ),
        }
    write_json(
        folder / ("full_source_audit.json" if centers else "masked_source_audit.json"),
        out,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--centers", action="store_true")
    o = p.parse_args()
    audit(o.folder, o.centers)
