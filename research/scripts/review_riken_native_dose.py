"""Compare the coupled cell with RIKEN's pooled dose contrasts and held MYC RNA."""
import argparse
import csv
import gzip
from math import log2
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.io import mmread

from challenge_riken_tgfb_doses import PREFIX, SOURCE_HASHES, tag_columns
from forecast_riken_tgfb_doses import OUT as REDUCED
from freeze_riken_native_dose import OUT
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def run(folder):
    require(sha(OUT) == "e7f26d60daff136e4852d15532e7b40811d3995b144a676095d7a77fdb29f147",
            "Changed held MYC or numerical forecast")
    native = read_json(OUT)["predicted"]
    reduced = read_json(REDUCED)
    measured = read_json(RESULTS/"tgfb_riken_dose_transfer.json.gz")
    for name,digest in SOURCE_HASHES.items():
        require(sha(folder/(PREFIX+name)) == digest, "Raw RIKEN file changed")
    with gzip.open(folder/(PREFIX+"Concentration_GBC_annotation_Samples.csv.gz"), "rt") as tag_stream:
        with gzip.open(folder/(PREFIX+"barcodes.tsv.gz"), "rt") as cell_stream:
            groups = tag_columns([s.strip() for s in cell_stream], csv.DictReader(tag_stream))
    doses = sorted(groups)
    with gzip.open(folder/(PREFIX+"genes.tsv.gz"), "rt") as stream:
        myc, = [i for i,row in enumerate(csv.reader(stream,delimiter="\t")) if row==["ENSG00000136997","MYC"]]
    with gzip.open(folder/(PREFIX+"matrix.mtx.gz"), "rb") as stream:
        raw = mmread(stream).tocsr()[[myc]]
    counts = np.array([raw[:,groups[d]].sum() for d in doses])
    require(counts.min()>=10, "MYC count below the predeclared floor")
    output = {}
    for norm, outcomes in measured["records"].items():
        scaled = counts / np.array(measured["summaries"][norm]["size_factors"])
        comparisons = {}
        for i,dose in enumerate(doses[1:],1):
            point = outcomes["vehicle"][f"0_to_{dose}"]
            fields = {"all":point, "historical":reduced["historical"], "remainder":reduced["remainder"]}
            panels = {}
            for panel, genes in fields.items():
                eligible = sorted(set(point)&set(genes))
                errors = {"constant":[], "reduced":[], "native":[]}
                for g in eligible:
                    y = point[g]["observed"]
                    errors["constant"].append(abs(y))
                    errors["reduced"].append(abs(y-point[g]["gated"]))
                    errors["native"].append(abs(y-native[str(dose)][g]))
                panels[panel] = {name:mean(err) for name,err in errors.items()}
            measured_myc = log2((scaled[i]+.5)/(scaled[0]+.5))
            pred = native[str(dose)]["MYC"]
            panels["MYC"] = dict(constant=abs(measured_myc),native=abs(measured_myc-pred))
            comparisons[str(dose)] = dict(MYC_observed=measured_myc,MYC_predicted=pred,panels=panels)
        pooled = {panel:{k:mean(r["panels"][panel][k] for r in comparisons.values()) for k in metrics}
                  for panel,metrics in comparisons[str(doses[1])]["panels"].items()}
        output[norm] = dict(doses=comparisons,means=pooled)
    return dict(raw_MYC_UMIs=dict(zip(doses,counts.tolist(),strict=True)),outcomes=output,
                native_forecast_sha256=sha(OUT),pooled_source_sha256=sha(RESULTS/"tgfb_riken_dose_transfer.json.gz"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_directory",type=Path)
    args = parser.parse_args()
    save(RESULTS/"tgfb_riken_native_dose_transfer.json.gz",run(args.source_directory))
