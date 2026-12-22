"""Prospectively compare the fixed delayed MYC models with GSE254479 RNA."""
import argparse
import csv
import gzip
import io
import json
import math
from hashlib import sha256

from fit_erk_rna_response import ROOT, background, forecast
from score_broad_rna_transfer import COUNT_SOURCE, download, grouped_log_fold, error_scores
from vhcell.myc_slow_transcription import apply_slow_myc_sbml

COHORT = "GSE254479"
ARMS = ("selected", "6h", "12h")
RESULTS = ROOT / "results"


def forecast_arm(arm):
    source = background()
    if arm != "selected":
        fitted = json.loads((RESULTS / f"myc_slow_{arm}_forecast.json").read_bytes())
        source = apply_slow_myc_sbml(source, fitted["tau_hours"], fitted["gain"])
        if sha256(source.encode()).hexdigest() != fitted["sbml_sha256"]:
            raise ValueError("Candidate differs from independently calibrated model")
    report = forecast(source, ["MYC"], COHORT)
    report["models"][arm] = report["models"].pop("erk_gene_gain")
    return report


def score():
    forecasts = {}
    hashes = {}
    seals = dict(line.split() for line in (RESULTS / "myc_9_to_15h_seals.txt").read_text().splitlines())
    for name in ARMS:
        body = (RESULTS / f"myc_9_to_15h_{name}.json").read_bytes()
        hashes[name] = sha256(body).hexdigest()
        if hashes[name] != seals[name]:
            raise ValueError("Candidate differs from forecast seal")
        forecasts[name] = json.loads(body)["models"][name]["MYC"]["rna_fold"]
    record = json.loads(gzip.decompress((RESULTS / "broad_rna_gse254479_score.json.gz").read_bytes()))
    with gzip.open(io.BytesIO(download(*COUNT_SOURCE)), "rt") as stream:
        rows = csv.reader(stream, delimiter="\t")
        header = next(rows)
        columns = [header.index(name) for name in record["file_columns"]]
        matching = [row for row in rows if row[0] == "MYC"]
    if len(matching) != 1 or record["source_sha256"]["counts"] != COUNT_SOURCE[2]:
        raise ValueError("Expected one MYC count row in the original assay")
    counts = [int(matching[0][i]) for i in columns]
    comparisons = {}
    for name, factors, omitted in [("primary",record["size_factors"],None),
                                   ("total_library",record["total_library_counts"],None),
                                   *((f"omit_{i}", record["size_factors"], i) for i in (1,2,3))]:
        observed = grouped_log_fold(counts,factors,record["times_minutes"],record["biological_labels"],omitted)
        if observed is None:
            raise ValueError("MYC normalized time group had a zero mean")
        comparisons[name] = dict(observed_fold=[math.exp2(x) for x in observed], mae_log2=error_scores(observed, forecasts),
                                 nine_hour_log2_error=error_scores(observed, forecasts, [1]))
    return dict(series=COHORT, minutes=[0,540,720,900], original_file_sha256=COUNT_SOURCE[2], forecast_sha256=hashes,
                panel_samples=record["file_columns"], raw_counts=counts, forecasts=forecasts, comparisons=comparisons)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=(*ARMS,"score"))
    action=parser.parse_args().action
    report=score() if action=="score" else forecast_arm(action)
    with (RESULTS / f"myc_9_to_15h_{action}.json").open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")
