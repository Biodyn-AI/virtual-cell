"""Compare published full-library reprocessing on the original E-MTAB-5370 endpoints."""
import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
from statistics import mean
import zipfile

from quantify_gupta_full_libraries import checksum
from score_dusp6_gse282654 import median_ratio_factors
from score_nuclear_rna_challenge import RUNS, SCORE, observed_contrast, score_group
from zeisel_precursor import ROOT, MISSES

SOURCE_SHA = "1627a1bde802422ba540573c4e92f0527572b0fd103f90fd91e540ced5c37866"


def sum_rows(rows, tx_to_gene, width):
    genes, seen = {}, set()
    for row in rows:
        source_id = row[0]
        if source_id in seen or len(row) != width+1:
            raise ValueError("Unexpected duplicate or incomplete quantification record")
        seen.add(source_id)
        gene = (tx_to_gene[source_id] if tx_to_gene is not None else source_id).split(".")[0]
        values = [float(x) for x in row[1:]]
        if not all(math.isfinite(x) and x >= 0 for x in values):
            raise ValueError("Invalid abundance")
        totals = genes.setdefault(gene,[0.]*width)
        for j,x in enumerate(values):
            totals[j] += x
    return genes


def run(source, ena):
    if checksum(source) != SOURCE_SHA:
        raise ValueError("DEE2 archive has changed")
    primary = json.loads(gzip.decompress(SCORE.read_bytes()))["genes"]
    forecasts = {arm:{g:row["forecast_log2"][arm] for g,row in primary.items()}
                 for arm in next(iter(primary.values()))["forecast_log2"]}
    panel = [g for g,row in primary.items() if row["primary"]]
    with ena.open() as stream:
        full_reads = {r["run_accession"]:int(r["read_count"]) for r in csv.DictReader(stream,delimiter="\t")}
    output = {}
    with zipfile.ZipFile(source) as z:
        def table(name):
            return csv.reader(io.TextIOWrapper(z.open("ERP020890_NA/"+name+".tsv")),delimiter="\t")
        qc = table("QC_Matrix")
        if next(qc)[1:] != RUNS or set(full_reads) != set(RUNS):
            raise ValueError("Unexpected original libraries")
        metrics = {row[0]:row[1:] for row in qc}
        if [int(v) for v in metrics["NumReadsTotal"]] != [full_reads[run] for run in RUNS]:
            raise ValueError("Alternative pipeline read counts differ from ENA")
        mapping = table("TxInfo")
        if next(mapping)[:2] != ["TxID","GeneID"]:
            raise ValueError("Unexpected tx-to-gene header")
        tx_to_gene = {row[0]:row[1] for row in mapping}
        for name, mapping in [("GeneCountMatrix",None),("TxCountMatrix",tx_to_gene)]:
            rows = table(name)
            if next(rows)[1:] != RUNS:
                raise ValueError("Run order differs")
            matrix = sum_rows(rows,mapping,len(RUNS))
            factors = median_ratio_factors(list(matrix.values()))
            curves = {g:observed_contrast(matrix[row["stable_id"]],factors)
                      for g,row in primary.items() if row["stable_id"] in matrix}
            discord = [g for g in panel if curves.get(g) is not None and curves[g]*primary[g]["observed_log2"] < 0]
            comparable = [g for g in panel if curves.get(g) is not None]
            output[name] = dict(size_factors=factors, normalization_genes=sum(min(x)>0 for x in matrix.values()),
                                primary=score_group(curves,forecasts,panel),double_misses=score_group(curves,forecasts,MISSES),
                                mean_absolute_difference_from_Atlas=mean(abs(curves[g]-primary[g]["observed_log2"])
                                                                          for g in comparable),
                                sign_disagreements_with_Atlas=discord,observed_log2=curves)
    return dict(original_score_sha256=checksum(SCORE),source_sha256=SOURCE_SHA,sensitivity=output,
                source="DEE2 ERP020890_NA, retrospective alternate processing of same six libraries")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("ena",type=Path)
    args=cli.parse_args()
    report=run(args.archive,args.ena)
    (ROOT/"results/nuclear_quantifier_sensitivity.json.gz").write_bytes(
        gzip.compress(json.dumps(report,sort_keys=True,allow_nan=False).encode(),mtime=0))
    for name,row in report["sensitivity"].items():
        print(name,row["primary"]["turnover"],row["mean_absolute_difference_from_Atlas"],len(row["sign_disagreements_with_Atlas"]))
