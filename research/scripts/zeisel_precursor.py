"""Reconstruct development-only intronic RNA curves from Zeisel's MCF10A arrays."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from score_exon_rna_transfer import CONFIG, matrix_signals, sample_groups

SOURCES = {
    "HuEx-1_0-st-v2.na24.hg18.probeset.csv.gz": "93da585502490efa1a0f8da82ad538758f9fc41d8f4f9a9277db7ace3c5eca54",
    "knownGene.txt.gz": "18f6e85c6bea5de1f9a90ce3dbc672b27eadec6b3bfded510feb783c51a749b1",
    "kgXref.txt.gz": "14b8f3bf87252d6434685bff59f84576c55b0ad2ad754d600f49ef5a29d823fb",
    "refGene.txt.gz": "0b85f9c5b59bd0d66d32bc945ef62158a0af30da74822c96953a6d4447587efd",
    "GSE24391_series_matrix.txt.gz": CONFIG["GSE24391"][4],
    "GPL5188_family.soft.gz.bytes0-104857599": "11d863abde729a05ed2438bebf946466e9da7d08efd3ef8faec5ad9c6d119bc2",
}
ROOT = Path(__file__).resolve().parents[1]
MISSES = "AKT2 BAD BRAF CASP6 CCNB1 CCNE2 CDK2 CFLAR E2F1 FOXO3 MAPK3 MTOR PIK3CA PLCG2 RAF1 RASGRP3".split()


def constitutive_intron(interval, strand, symbols, transcripts):
    """Treat coordinates as half-open. Exclude overlaps on either DNA strand."""
    start, end = interval
    inside = False
    for symbol, direction, left, right, exons in transcripts:
        if end <= left or start >= right:
            continue
        if symbol not in symbols or direction != strand:
            return False
        if any(start < stop and end > begin for begin, stop in exons):
            return False
        inside |= left <= start and end <= right
    return inside


def summarize(probes, times):
    # Stable probe membership ensures changing which probes pass cannot generate a time trend.
    passing = {p: v for p, v in probes.items() if len(v) == 3*len(times) and
               all(math.isfinite(x) and x > 8 for x in v)}
    evidence = dict(eligible=len(passing) >= 4, dynamic_supported=False, precursor_log2=None,
                    above_threshold_probes=sorted(passing))
    if not evidence["eligible"]:
        evidence["reason"] = "Fewer than four unique intronic probe sets above eight in all 21 arrays"
        return evidence

    def reduce_labels(labels):
        curves = []
        for values in passing.values():
            groups = [mean(values[3*t+i] for i in labels) for t in range(len(times))]
            curves.append([math.log2(x/groups[0]) for x in groups])
        return [median(column) for column in zip(*curves)], curves

    curve, individual = reduce_labels(range(3))
    by_label = {label: reduce_labels([i])[0] for i, label in enumerate("ABC")}
    peak = max(range(1, len(times)), key=lambda i: abs(curve[i]))
    peak_value = curve[peak]
    agreeing = mean(float(row[peak]*peak_value > 0) for row in individual)
    deviations = [abs(row[peak]-peak_value) for row in by_label.values()]
    evidence.update(precursor_log2=curve, label_log2=by_label,
                    leave_one_label_out={label: reduce_labels([j for j in range(3) if j != i])[0]
                                         for i, label in enumerate("ABC")},
                    peak_minute=times[peak], peak_log2=peak_value, peak_label_mad=median(deviations),
                    peak_probe_sign_agreement=agreeing,
                    dynamic_supported=(abs(peak_value) >= 0.15 and agreeing >= 0.75 and
                                       all(row[peak]*peak_value > 0 for row in by_label.values()) and
                                       abs(peak_value) >= 2*median(deviations)))
    return evidence


def index_transcripts(raw, aliases):
    def rows(filename):
        with gzip.open(raw/filename, "rt") as stream:
            yield from csv.reader(stream, delimiter="\t")
    symbols = {row[0]: row[4] for row in rows("kgXref.txt.gz")}
    regional, targets = defaultdict(list), defaultdict(set)
    for source in ("knownGene", "refGene"):
        for row in rows(source+".txt.gz"):
            # refGene has a UCSC bin column that precedes the transcript name.
            fields = row if source == "knownGene" else row[1:]
            symbol = symbols.get(fields[0], "") if source == "knownGene" else fields[11]
            entries = [[int(x) for x in item.rstrip(",").split(",")] for item in fields[8:10]]
            start, end = map(int, fields[3:5])
            record = (symbol, fields[2], start, end, tuple(zip(*entries)))
            for region in range(start//50000, (end-1)//50000+1):
                key = (fields[1], region)
                regional[key].append(record)
                if symbol in aliases:
                    targets[key].add(aliases[symbol])
    return regional, targets


def map_probes(raw, roster):
    aliases = {symbol: gene for gene, row in roster.items() if not row["quarantine"]
               for symbol in row["accepted_symbols"]}
    if len(aliases) != sum(len(row["accepted_symbols"]) for row in roster.values() if not row["quarantine"]):
        raise ValueError("Ambiguous target alias")
    regional, targets = index_transcripts(raw, aliases)
    core = {p: gene for gene, row in roster.items() if not row["quarantine"] for p in row["core_probes"]}
    clusters, positions = defaultdict(set), {}
    with gzip.open(raw/"GPL5188_family.soft.gz.bytes0-104857599", "rt") as stream:
        for line in stream:
            if line.strip() == "!platform_table_begin":
                break
        names = next(stream).rstrip().split("\t")
        cols = [names.index(k) for k in ("ID", "seqname", "RANGE_STRAND", "RANGE_START",
                                          "RANGE_STOP", "transcript_cluster_id", "probeset_type")]
        for line in stream:
            if line.strip() == "!platform_table_end":
                break
            fields = line.rstrip("\n").split("\t")
            probe, chrom, strand, start, stop, cluster, kind = [fields[i] for i in cols]
            if probe in core:
                clusters[cluster].add(core[probe])
            if kind == "main" and start.isdigit() and (chrom, (int(start)-1)//50000) in targets:
                positions[probe] = (chrom, strand, start, stop, cluster)

    mapped = defaultdict(dict)
    with gzip.open(raw/"HuEx-1_0-st-v2.na24.hg18.probeset.csv.gz", "rt") as stream:
        reader = csv.reader(line for line in stream if not line.startswith("#"))
        header = next(reader)
        unique, kind = header.index("crosshyb_type"), header.index("probeset_type")
        for row in reader:
            probe = row[0]
            if probe not in positions or row[unique] != "1" or row[kind] != "main":
                continue
            chrom, strand, start_text, end_text, cluster = positions[probe]
            if tuple(row[1:5])+ (row[6],) != positions[probe] or len(clusters.get(cluster, ())) != 1:
                continue
            gene, = clusters[cluster]
            # NetAffx coordinates are 1-based inclusive; UCSC genePred uses half-open intervals.
            start, end = int(start_text)-1, int(end_text)
            nearby = {tx for block in range(start//50000, (end-1)//50000+1)
                      for tx in regional.get((chrom, block), ())}
            symbols = set(roster[gene]["accepted_symbols"])
            if constitutive_intron((start, end), strand, symbols, nearby):
                mapped[gene][probe] = dict(chrom=chrom, strand=strand, start0=start, end0=end,
                                           cluster=cluster)
    return mapped


def exon_curve(signals, labels, times=None):
    """Reproduce the registered exon score for a fixed subset of harvest labels."""
    if times is None:
        times = list(range(len(next(iter(signals.values())))//3))
    rows = []
    for values in signals.values():
        groups = [mean(values[3*t+"ABC".index(i)] for i in labels) for t in range(len(times))]
        rows.append([math.log2(v/groups[0]) if min(v, groups[0]) > 0 else None for v in groups])
    return [median(present) if present else None for t in range(len(times))
            for present in [[row[t] for row in rows if row[t] is not None]]]


def exon_replicates(raw, roster, stored):
    times = CONFIG["GSE24391"][0]
    sets = {g: row["core_probes"] for g, row in roster.items() if not row["quarantine"]}
    signals = matrix_signals((raw/"GSE24391_series_matrix.txt.gz").read_bytes(), "GSE24391",
                             {p for probes in sets.values() for p in probes})
    output = {}
    for gene, probes in sets.items():
        available = {p: signals[p] for p in probes if p in signals}
        full = exon_curve(available, "ABC", times)
        if full != stored[gene]["observed_log2"]:
            raise ValueError(f"Replicate reconstruction differs from original exon trajectory: {gene}")
        output[gene] = dict(exonic_log2=full, label_log2={l: exon_curve(available, l, times) for l in "ABC"},
                            leave_one_label_out={l: exon_curve(available, "ABC".replace(l, ""), times)
                                                 for l in "ABC"})
    return dict(series="GSE24391", minutes=times, genes=output, matrix_sha256=CONFIG["GSE24391"][4])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"results/zeisel_precursor_curves.json.gz")
    parser.add_argument("--exon-replicates", action="store_true")
    args = parser.parse_args()
    for filename, expected in SOURCES.items():
        if hashlib.sha256((args.raw/filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source digest differs for {filename}")
    roster = json.loads(gzip.decompress((ROOT/"results/flat90_external_registration.json.gz").read_bytes()))["genes"]
    exonic = json.loads(gzip.decompress((ROOT/"results/flat90_gse24391_score.json.gz").read_bytes()))["genes"]
    if args.exon_replicates:
        if args.output == ROOT/"results/zeisel_precursor_curves.json.gz":
            raise ValueError("Supply a separate --output path for the exon replicate artifact")
        output = exon_replicates(args.raw, roster, exonic)
        args.output.write_bytes(gzip.compress(json.dumps(output, sort_keys=True).encode(), mtime=0))
        return
    mapped = map_probes(args.raw, roster)
    signals = matrix_signals((args.raw/"GSE24391_series_matrix.txt.gz").read_bytes(), "GSE24391",
                             {p for probes in mapped.values() for p in probes})
    times = CONFIG["GSE24391"][0]
    genes = {}
    for gene, identity in roster.items():
        annotation = mapped.get(gene, {})
        evidence = summarize({p: signals[p] for p in annotation if p in signals}, times)
        genes[gene] = dict(stable_id=identity["id"], quarantine=identity["quarantine"],
                           intronic_probes=annotation, array_present=sum(p in signals for p in annotation),
                           exonic_log2=exonic[gene]["observed_log2"], **evidence)
        if identity["quarantine"]:
            genes[gene]["reason"] = identity["quarantine"]
    samples, minutes, labels, _ = sample_groups("GSE24391")
    groups = {}
    for name, ids in [("resolved", [g for g in genes if not genes[g]["quarantine"]]),
                      ("double_misses", MISSES)]:
        groups[name] = dict(n=len(ids), mapped=[g for g in ids if genes[g]["intronic_probes"]],
                            eligible=[g for g in ids if genes[g]["eligible"]],
                            dynamic_supported=[g for g in ids if genes[g]["dynamic_supported"]])
    output = dict(series="GSE24391", status="development", minutes=times, sample_ids=samples,
                  sample_elapsed_minutes=minutes, labels=labels, source_sha256=SOURCES, groups=groups, genes=genes)
    args.output.write_bytes(gzip.compress(json.dumps(output, sort_keys=True, allow_nan=False).encode(), mtime=0))
    print({group: {k: len(v) if isinstance(v, list) else v for k, v in row.items()}
           for group, row in groups.items()})


if __name__ == "__main__":
    main()
