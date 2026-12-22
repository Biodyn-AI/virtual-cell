"""Read canonical histone and unique MYC peptides in the original combined-ligand TMT channels."""
import argparse
from collections import defaultdict
import csv
import json
from math import isfinite, log2
from pathlib import Path
from statistics import median

from audit_myc_histone_observation import analyze, reference_fold
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def reporter_log_ratio(row, numerator, denominator, hour):
    try:
        first, second = [float(row[f"{arm}_{hour}hr"]) for arm in (numerator, denominator)]
    except ValueError:
        return None
    if min(first, second) > 0 and isfinite(first) and isfinite(second):
        return log2(first / second)
    return None


def review(directory):
    source = read_json(RESULTS / "myc_mclean_tmt_24h.json")
    expected = read_json(RESULTS / "myc_histone_observation.json")
    regenerated = analyze(directory)
    require(json.loads(json.dumps(regenerated)) == expected, "Complete exact-proteome histone replay changed")
    # The all-identifications RNA-independent pool is used before channel-specific quality and coverage.
    family = {sequence: f for v in expected["hours"].values()
              for f, rows in v["all_identifications"]["peptide_folds"].items() for sequence in rows}
    require(len(family) == expected["matched_canonical_peptides"], "Canonical peptide coverage is incomplete")
    myc = {v["sequence"] for v in source["peptides"] if v["matches_il_equivalent"] == ["sp|P01106|MYC_HUMAN"]}
    path = directory / "search/abundance_gene_None.tsv"
    require(sha(path) == source["files"]["gene"]["sha256"], "Gene-level TMT source changed")
    with path.open() as stream:
        gene, = [r for r in csv.DictReader(stream, delimiter="\t") if r["Index"] == "MYC"]
    with (directory / "metadata/experiment_annotation.tsv").open() as stream:
        channels = {r["sample"]: r for r in csv.DictReader(stream, delimiter="\t") if r["sample_name"] != "empty"}
    with (directory / "search/abundance_peptide_None.tsv").open() as stream:
        relevant = [r for r in csv.DictReader(stream, delimiter="\t") if r["Peptide"].replace("I", "L") in family or
                    (r["Gene"] == "MYC" and r["Peptide"] in myc)]
    out = {}
    for hour in (1, 24):
        out[hour] = {}
        for numerator, denominator in (("egf_tgf", "egf"), ("egf", "pbs"), ("egf_tgf", "pbs"), ("tgf", "pbs")):
            physical = [channels[f"{arm}_{hour}hr"] for arm in (numerator, denominator)]
            require(physical[0]["plex"] == physical[1]["plex"] and physical[0]["channel"] != physical[1]["channel"],
                    "Expression contrast does not use distinct channels of one plex")
            summary = {}
            for label, threshold in (("primary", .99), ("all_identifications", 0.)):
                histones = defaultdict(lambda: defaultdict(list))
                target = defaultdict(list)
                for row in relevant:
                    sequence = row["Peptide"].replace("I", "L")
                    ratio = reporter_log_ratio(row, numerator, denominator, hour)
                    if ratio is None or float(row["MaxPepProb"]) < threshold:
                        continue
                    if sequence in family:
                        histones[family[sequence]][sequence].append(ratio)
                    else:
                        target[row["Peptide"]].append(ratio)
                gene_ratio = reporter_log_ratio(gene, numerator, denominator, hour)
                h = reference_fold(histones, 2 ** gene_ratio)
                if numerator == "egf" and denominator == "pbs":
                    require(h["families"] == expected["hours"][str(hour)][label]["families"], "Histone replay changed")
                require(h["histone_fold"] is not None and target, "Insufficient canonical MYC or histone peptides")
                folds = {sequence: 2 ** median(values) for sequence, values in target.items()}
                peptide_fold = 2 ** median(log2(v) for v in folds.values())
                summary[label] = dict(gene_vs_histone=h, MYC_sequence_folds=folds, MYC_sequence_median=peptide_fold,
                                      MYC_sequence_median_over_histones=peptide_fold / h["histone_fold"],
                                      histone_sequence_folds={f: {s: 2 ** median(v) for s, v in q.items()} for f, q in histones.items()})
            out[hour][numerator + "_vs_" + denominator] = dict(channels=physical, scores=summary)
    return dict(contrasts=out, source_sha256=expected["source_sha256"], gene_source_sha256=sha(path),
                FASTA_records=expected["FASTA_records"], canonical_candidates=expected["matched_canonical_peptides"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    save(RESULTS / "myc_conditioned_histone_peptides.json.gz", review(parser.parse_args().directory))
