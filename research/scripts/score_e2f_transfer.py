"""Evaluate frozen cell-cycle promoter RNA trajectories in registered MCF10A cohorts."""
import argparse
import gzip
import json
import math
from pathlib import Path

import score_broad_rna_transfer as late
import score_exon_rna_transfer as early
from score_gse6784_pulses import need, sha

GENES = ("CDC25A", "CCNA2", "CCNE1", "CDK1")
ARMS = {"selected", "e2f_cycle"}
GRIDS = {**late.TIMES, **{series: config[0] for series, config in early.CONFIG.items()}}
PREPARATION = {"GSE254479": (48, 3.12), "GSE24391": (48, 3.12),
               "GSE6784": (24, 3.12), "GSE53405": (18, 1.56)}
FINAL_ARMS = ARMS | {"e2f_slow_cycle"}
REGISTERED_ARMS = {"GSE254479": ARMS, "GSE24391": ARMS, "GSE6784": FINAL_ARMS, "GSE53405": FINAL_ARMS}
ENTREZ = {"CDC25A": "993", "CCNA2": "890", "CCNE1": "898", "CDK1": "983"}
# GPL5188 predates the HGNC renaming of CDC2 to CDK1, NCBI Gene 983.
EXON_SYMBOLS = {"CDC25A": "CDC25A", "CCNA2": "CCNA2", "CCNE1": "CCNE1", "CDK1": "CDC2"}


def frozen_models(raw, digest, series):
    need(sha(raw) == digest, "FORECAST_SHA")
    document = json.loads(raw)
    times = GRIDS[series]
    prep_hours, dose = PREPARATION[series]
    need(document.get("series") == series and document.get("rna_minutes") == times
         and document.get("deprivation_hours") == prep_hours and document.get("bolus_nM") == dose,
         "E2F_FORECAST_CONTEXT")
    models = document.get("models")
    need(isinstance(models, dict) and models.keys() == REGISTERED_ARMS[series], "REGISTERED_E2F_ARMS")
    for panel in models.values():
        need(isinstance(panel, dict) and panel.keys() == set(GENES), "REGISTERED_E2F_GENES")
        for row in panel.values():
            folds = row.get("rna_fold") if isinstance(row, dict) else None
            need(isinstance(folds, list) and len(folds) == len(times) and folds[0] == 1
                 and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in folds),
                 "POSITIVE_OWN_BASELINE_RNA")
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=GRIDS)
    parser.add_argument("--forecast", type=Path, required=True)
    parser.add_argument("--forecast-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = frozen_models(args.forecast.read_bytes(), args.forecast_sha256, args.series)
    if args.series == "GSE254479":
        report = late.count_evaluation(models, GENES)
    elif args.series == "GSE6784":
        report = late.array_evaluation(models, ENTREZ, seen_genes=())
    else:
        historical = early.read_core_annotation(EXON_SYMBOLS.values())
        mapping = {gene: historical[symbol] for gene, symbol in EXON_SYMBOLS.items()}
        report = early.evaluate_models(models, args.forecast_sha256, args.series, mapping)
        report["historical_exon_symbols"] = EXON_SYMBOLS
    report.update(series=args.series, forecast_sha256=args.forecast_sha256, minutes=GRIDS[args.series],
                  scorer_sha256=sha(Path(__file__).read_bytes()),
                  count_scorer_sha256=sha(Path(late.__file__).read_bytes()),
                  exon_scorer_sha256=sha(Path(early.__file__).read_bytes()))
    payload = json.dumps(report, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    main()
