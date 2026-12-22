"""Compare Zeisel intron summaries on the identical pre-registered probe sets."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median

from quantify_gupta_full_libraries import checksum
from score_exon_rna_transfer import CONFIG, matrix_signals
from zeisel_precursor import ROOT, MISSES


def upper_fc(log_folds):
    # The paper used the maximum below ten probes. State the interpolation convention
    # for larger panels because the original software's percentile implementation is unknown.
    folds = sorted(2**x for x in log_folds)
    if len(folds) < 10:
        return math.log2(folds[-1])
    position = (len(folds)-1)*0.9
    left = math.floor(position)
    fraction = position-left
    return math.log2(folds[left]*(1-fraction)+folds[math.ceil(position)]*fraction)


def run(matrix):
    original = ROOT/"results/zeisel_precursor_curves.json.gz"
    source = json.loads(gzip.decompress(original.read_bytes()))
    if checksum(matrix) != CONFIG["GSE24391"][4]:
        raise ValueError("Wrong source matrix")
    qualifying = {g:r for g,r in source["genes"].items() if r["eligible"]}
    signals = matrix_signals(matrix.read_bytes(), "GSE24391",
                             {p for r in qualifying.values() for p in r["above_threshold_probes"]})
    output = {}
    for g,r in qualifying.items():
        curves = []
        for probe in r["above_threshold_probes"]:
            values = signals[probe]
            grouped = [mean(values[i:i+3]) for i in range(0,len(values),3)]
            curves.append([math.log2(x/grouped[0]) for x in grouped])
        if [median(col) for col in zip(*curves)] != r["precursor_log2"]:
            raise ValueError("Pooled fixed-probe median differs from registered curve")
        upper = [upper_fc(col) for col in zip(*curves)]
        index = source["minutes"].index(r["peak_minute"])
        output[g] = dict(upper_log2=upper, median_log2=r["precursor_log2"], peak_minute=r["peak_minute"],
                         median_peak=r["peak_log2"], upper_at_median_peak=upper[index],
                         same_sign=upper[index]*r["peak_log2"] > 0, dynamic_supported=r["dynamic_supported"])
    groups = {}
    for group, panel in [("all_detected",list(output)), ("supported",[g for g,r in output.items() if r["dynamic_supported"]]),
                         ("double_misses",[g for g in MISSES if g in output])]:
        groups[group] = dict(n=len(panel),same_sign=sum(output[g]["same_sign"] for g in panel),
                             sign_disagreements=[g for g in panel if not output[g]["same_sign"]])
    return dict(series="GSE24391",role="development sensitivity",minutes=source["minutes"],groups=groups,genes=output,
                curve_sha256=checksum(original), matrix_sha256=checksum(matrix))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix",type=Path)
    parser.add_argument("--output",type=Path,default=ROOT/"results/zeisel_intron_aggregation_sensitivity.json.gz")
    args=parser.parse_args()
    comparison=run(args.matrix)
    args.output.write_bytes(gzip.compress(json.dumps(comparison,sort_keys=True).encode(),mtime=0))
    print(comparison["groups"])
