"""Compare sealed computational predictions with an independent German physical assay plate."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_drug_data import digest, write_json
from repeat_drug_sequential import crossed_gain
from repeat_drug_tabicl_score import assess

GERMAN_REPEATS = """
a<-commandArgs(TRUE);env<-new.env();invisible(load(a[1],envir=env));s<-env$screenData
keep<-which(!s$plate_above_0.3sdev & s$diagnosis=="AML" & s$concentration>0)
labels<-data.frame(specimen=as.character(s$sampleID[keep]),chemical=as.character(s$Drug[keep]),logdose=round(log10(s$concentration[keep]),8),row=keep,
                   batch=as.character(s$batch[keep]),plate=as.character(s$plateID[keep]),well=as.character(s$wellID[keep]))
requested<-read.csv(a[2],stringsAsFactors=FALSE);both<-merge(requested,labels,by=c("specimen","chemical","logdose"))
counts<-aggregate(plate~curve,both,function(x)length(unique(x)));phys<-both[both$curve %in% counts$curve[counts$plate>=2],]
phys$value<-s$normVal[phys$row];write.csv(phys[c("curve","batch","plate","well","value")],a[3],row.names=FALSE)
"""


def evaluate(folder):
    frozen = json.loads((folder / "followup_forecast_seal.json").read_text())
    nom = frozen["selected"]
    if (
        digest(folder / "followup_forecasts.npz") != frozen["forecasts"]
        or not (folder / "frozen_repeat.md").exists()
    ):
        raise ValueError("Missing registered repeat design or changed forecasts")
    meta = pd.read_json(
        folder / "patient_roster.jsonl",
        lines=True,
        dtype={"patient": str, "specimen": str},
    )
    with np.load(folder / "followup_forecasts.npz") as bank:
        lab = bank["site"] == "Heidelberg primary"
        names = bank["names"].tolist()
        pred = bank["values"][:, lab]
        families = bank["family"][lab]
        drugs = bank["drug"][lab]
        r = meta.loc[bank["registry_index"][lab]]
    req = pd.DataFrame(
        {
            "specimen": r.specimen,
            "chemical": r.source_drug,
            "logdose": np.log10([g[2] for g in r.dose]).round(8),
            "curve": np.arange(len(r)),
        }
    )
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        source, out = [Path(temp) / name for name in ("requested.csv", "wells.csv")]
        req.to_csv(source, index=False)
        subprocess.run(
            [
                "Rscript",
                "-e",
                GERMAN_REPEATS,
                str(folder / "source/SMARTrial_data.RData"),
                str(source),
                str(out),
            ],
            check=True,
        )
        raw = pd.read_csv(out)
    if raw.duplicated(["curve", "batch", "plate", "well"]).any():
        raise ValueError("One physical well duplicated")
    pairs = []
    for i, series in raw.sort_values(["curve", "batch", "plate", "well"]).groupby(
        "curve"
    ):
        if series.plate.nunique() != 2 or len(series) != 2:
            raise ValueError("Ambiguous independent plate pair")
        if np.isfinite(series.value).all():
            pairs.append((i, *series.value))
    ids = np.array([p[0] for p in pairs])
    first = np.array([p[1] for p in pairs])
    actual = np.array([p[2] for p in pairs])
    methods = [*names, "first_physical_plate"]
    v = np.r_[pred[:, ids], first[None, :]]
    f = families[ids]
    d = drugs[ids]
    result = assess(methods, v, actual, f, d, candidate=nom, original_names=names[:48])
    ix = names.index(nom)
    gain = crossed_gain(v[[ix, -1]], actual, f, d, 0, 0.0125)
    upper = crossed_gain(v[[ix, -1]], actual, f, d, 0, 0.9875)
    difference = np.abs(first - actual)
    write_json(
        folder / "followup_repeat.json",
        {
            "selected": nom,
            "measured_pairs": len(ids),
            "eligible_pairs": raw.curve.nunique(),
            "patients": len(set(f)),
            "drugs": len(set(d)),
            "rank_with_reference": 1
            + sum(e < result["mae"][nom] for e in result["mae"].values()),
            "model_gain_over_first_plate": gain["gain"],
            "CI97.5": [gain["lower_one_sided"], upper["lower_one_sided"]],
            "replicate_absolute_error_quantiles": dict(
                zip(
                    ["0.0", "0.25", "0.50", "0.75", "1.0"],
                    np.quantile(difference, [0, 0.25, 0.5, 0.75, 1]).tolist(),
                    strict=True,
                )
            ),
            "scoring": result,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    evaluate(p.parse_args().folder)
