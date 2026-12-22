"""Reconstruct the native RNA count tensor independently with htslib aligned pairs."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def eligible_intervals(lines):
    by_gene = defaultdict(set)
    for row in lines:
        chrom, start, end, label, _, strand = row.rstrip().split("\t")[:6]
        gene = re.split("[._]", label, maxsplit=1)[0]
        if re.fullmatch("ENSG[0-9]+", gene) and int(start) < int(end):
            by_gene[gene].add((chrom, int(start), int(end), strand))
    return {gene: bounds.pop() for gene, bounds in sorted(by_gene.items()) if len(bounds) == 1}


def build_index(regions, fetch):
    groups = defaultdict(list)
    for i, (chrom, lo, hi, strand) in enumerate(regions.values()):
        bases = fetch(chrom, lo, hi).upper()
        if len(bases) != hi - lo:
            raise ValueError(f"Incomplete reference at {chrom}:{lo}-{hi}")
        groups[chrom, strand].append((lo, hi, i, bases))
    index = {}
    for key, entries in groups.items():
        entries.sort()
        # A long enclosing interval can start before many shorter intervals.
        starts = [lo for lo, _, _, _ in entries]
        furthest_end = np.maximum.accumulate([hi for _, hi, _, _ in entries]).tolist()
        index[key] = (starts, furthest_end, entries)
    return index


def count_region(lane, pairs, calls, reverse):
    if lane is None or not pairs:
        return None
    starts, furthest_end, entries = lane
    positions = [pos for _, pos in pairs]
    first = bisect_right(furthest_end, positions[0])
    stop = bisect_right(starts, positions[-1])
    assigned = None
    original, converted = ("A", "G") if reverse else ("T", "C")
    for lo, hi, gene_index, reference in entries[first:stop]:
        begin, end = bisect_left(positions, lo), bisect_left(positions, hi)
        if begin == end:
            continue
        if assigned is not None:
            return None
        opportunities = conversions = 0
        for read_pos, genome_pos in pairs[begin:end]:
            if reference[genome_pos-lo] == original:
                opportunities += 1
                conversions += calls[read_pos] == converted
        assigned = gene_index, opportunities, conversions
    return assigned


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recount(folder, prefix, runtime):
    import pysam

    sample_path = folder / "sample.json"
    sample = json.loads(sample_path.read_text())
    record_path = folder / "sampled_indices.tsv.gz"
    if sha256(record_path) != sample["records"]:
        raise ValueError("Sampled identifiers differ from their issued receipt")
    lane_info = sample["lanes"]
    cultures = sorted({row["culture"] for row in lane_info.values()})
    culture_id = {culture: i for i, culture in enumerate(cultures)}
    by_read = {}
    by_run = Counter()
    with gzip.open(record_path, "rt") as records:
        next(records)
        for row in records:
            run, culture, _, name = row.rstrip().split("\t")
            if lane_info[run]["culture"] != culture or name in by_read:
                raise ValueError("Duplicate or misassigned source identifier")
            by_read[name] = culture_id[culture]
            by_run[run] += 1
    assert by_run == {run: lane["sampled"] for run, lane in lane_info.items()}
    bed = runtime / "annotation/exact_source.bed"
    with bed.open() as stream:
        regions = eligible_intervals(stream)
    with pysam.FastaFile(str(runtime / "ucsc_hg38/hg38.fa")) as fasta:
        index = build_index(regions, fasta.fetch)
    counts = np.zeros((len(cultures), len(regions), 2, 3), dtype=np.int64)
    bam = folder / (prefix + ".sorted.bam")
    mapped = json.loads((folder / "mapped.json").read_text())
    if sha256(bam) != mapped["bam"]:
        raise ValueError("Alignment digest differs from its mapping receipt")
    with pysam.AlignmentFile(str(bam), "rb") as alignments:
        for read in alignments.fetch(until_eof=True):
            if read.is_secondary or read.is_supplementary:
                continue
            culture = by_read.pop(read.query_name)
            if read.is_unmapped:
                continue
            lane = index.get((read.reference_name, "-" if read.is_reverse else "+"))
            if lane is None:
                continue
            hit = count_region(lane, read.get_aligned_pairs(matches_only=True),
                               read.query_sequence.upper(), read.is_reverse)
            if hit is None:
                continue
            gene, depth, events = hit
            counts[culture, gene, 0] += (1, depth, events)
            if read.get_tag("NH") == 1:
                counts[culture, gene, 1] += (1, depth, events)
    assert not by_read
    issued = folder / (prefix + "_gene_counts.npz")
    receipt = json.loads((folder / "measurement.json").read_text())
    assert sha256(issued) == receipt["gene_counts"] and sha256(bed) == receipt["annotation"]
    with np.load(issued) as expected:
        assert expected["cultures"].tolist() == cultures and expected["genes"].tolist() == list(regions)
        bounds = np.array(list(regions.values()), dtype=str)
        np.testing.assert_array_equal(expected["bounds"], bounds)
        np.testing.assert_array_equal(expected["counts"], counts)
    return dict(bam=mapped["bam"], intervals=receipt["annotation"], reference=receipt["reference"],
                issued_counts=receipt["gene_counts"], sampled_records=sample["records"],
                primary_reads=sum(by_run.values()), assigned_reads=int(counts[:, :, 0, 0].sum()),
                genes=len(regions), cultures=cultures, counts_compared=counts.size,
                totals_by_culture_mode_field=counts.sum(axis=1).tolist(), maximum_absolute_difference=0,
                pysam=pysam.__version__, source=sha256(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prefix", choices=("baseline", "two_hour", "four_hour", "eight_hour"))
    parser.add_argument("runtime", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = recount(args.folder, args.prefix, args.runtime)
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
