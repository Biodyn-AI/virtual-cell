"""Link independently measured transcript starts to a gene and its receiving RNA interval."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import re

import numpy as np
from scipy.special import logsumexp


def transcript_index(lines):
    loci = defaultdict(list)
    for row in lines:
        if row.startswith("#"):
            continue
        fields = row.rstrip().split("\t")
        if fields[2] != "transcript":
            continue
        gene = re.search(r'\bgene_id "(ENSG\d+)(?:\.\d+)?"', fields[8])
        isoform = re.search(r'\btranscript_id "(ENST\d+)(?:\.\d+)?"', fields[8])
        if not (gene and isoform):
            continue
        chrom, strand = fields[0].removeprefix("chr"), fields[6]
        lo, hi = int(fields[3])-1, int(fields[4])-1
        start, end = (lo, hi) if strand == "+" else (hi, lo)
        loci[chrom, strand].append((start, gene[1], end, isoform[1]))
    index = {}
    for key, entries in loci.items():
        entries.sort()
        index[key] = ([entry[0] for entry in entries], entries)
    return index


def annotate_start(index, chrom, strand, position, radius, ends):
    """Require a unique gene for both one- and zero-based interpretations of the source."""
    starts, transcripts = index.get((chrom, strand), ([], []))
    matches = set()
    for site in (position, position-1):
        begin, end = bisect_left(starts, site-radius), bisect_right(starts, site+radius)
        if begin == end:
            return None
        matches.update(transcripts[begin:end])
    genes = {record[1] for record in matches}
    if len(genes) != 1:
        return None
    gene = genes.pop()
    linked = False
    if gene in ends:
        contig, direction, lo, hi = ends[gene]
        linked = contig == chrom and strand == direction and all(lo <= end < hi for _, _, end, _ in matches)
    return gene, linked, len({transcript for _, _, _, transcript in matches})


def decay_ratio(half_lives, start, end):
    """Survival at two clocks for isoforms with equal labeled abundance at the start of chase."""
    h = np.asarray(half_lives, dtype=float)
    if h.ndim != 1 or not h.size or np.any(~np.isfinite(h) | (h <= 0)) or not 0 <= start <= end:
        raise ValueError("Expected positive measured lifetimes and ordered chase times")
    rate = np.log(2) / h
    return float(np.exp(logsumexp(-end*rate) - logsumexp(-start*rate)))
