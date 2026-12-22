"""Read selected interval counts from a native HeLa SLAM-DUNK table."""

import gzip
import re
import numpy as np


def read_selected(path, selected):
    """Return read depth, T coverage, conversions and reference T count in caller order.

    Coordinates and gene/strand are checked before converting any measurement
    fields. This allows calibration projections from files that also contain
    withheld genes.
    """
    lookup = {tuple(key): i for i, key in enumerate(selected)}
    if len(lookup) != len(selected):
        raise ValueError("Duplicate requested identity")
    counts = np.full((len(lookup), 4), -1, dtype=np.int64)
    with gzip.open(path, "rb") as stream:
        if not stream.readline().startswith(b"#slamdunk") or not stream.readline().startswith(b"#annotation:"):
            raise ValueError("Missing native SLAM-DUNK headers")
        header = stream.readline().rstrip().decode().split("\t")
        if header[:6] != ["Chromosome", "Start", "End", "Name", "Length", "Strand"]:
            raise ValueError("Unexpected coordinate fields")
        tails = [header.index(name) - 6 for name in
                 ("ReadCount", "CoverageOnTs", "ConversionsOnTs", "Tcontent")]
        for line in stream:
            chrom, lo, hi, feature, _, strand, remaining = line.rstrip().split(b"\t", 6)
            gene = re.fullmatch(rb"(ENSG\d+)(?:\.\d+)?(?:_ExSegm\d+)?", feature)
            if gene is None:
                continue
            contig = chrom.decode().removeprefix("chr")
            key = (gene[1].decode(), "M" if contig == "MT" else contig,
                   strand.decode(), int(lo), int(hi))
            idx = lookup.get(key)
            if idx is None:
                continue
            fields = remaining.split(b"\t")
            entry = [int(fields[j]) for j in tails]
            if min(entry) < 0 or entry[2] > entry[1]:
                raise ValueError("Invalid measured conversion count")
            if counts[idx, 0] >= 0 and not np.array_equal(counts[idx], entry):
                raise ValueError("Conflicting repeated source interval")
            counts[idx] = entry
    if np.any(counts < 0):
        raise ValueError("At least one requested interval was absent")
    return counts
