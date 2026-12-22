"""Count conversion-positive reads in the same annotated intervals across laboratories."""
from collections import defaultdict
import numpy as np
from repeat_hek_alignment_recount import build_index, count_region
from repeat_rna_interval_readout import aligned_segments, conversion_counts


def cigar_counter(regions, fetch):
    """Use a separate interval lookup and CIGAR parser to verify the htslib result."""
    bins = defaultdict(list)
    intervals = []
    for gene, (chrom, lo, hi, strand) in enumerate(regions.values()):
        bases = fetch(chrom, lo, hi).upper()
        if len(bases) != hi - lo:
            raise ValueError("Incomplete annotated reference interval")
        intervals.append((lo, hi, bases))
        for bucket in range(lo//4096, (hi-1)//4096 + 1):
            bins[chrom, strand, bucket].append(gene)

    def match(record, calls, strand):
        spans = aligned_segments(record.reference_start, record.cigarstring, len(calls))
        hits = set()
        for start, end, _ in spans:
            for bucket in range(start//4096, (end-1)//4096 + 1):
                for gene in bins.get((record.reference_name, strand, bucket), ()):
                    lo, hi, _ = intervals[gene]
                    if lo < end and start < hi:
                        hits.add(gene)
        if len(hits) != 1:
            return None
        gene = hits.pop()
        lo, hi, bases = intervals[gene]
        def interval_reference(left, right):
            return bases[left-lo:right-lo]
        coverage, events = conversion_counts(spans, calls, interval_reference, record.is_reverse, lo, hi)
        return gene, coverage, events
    return match


def count_libraries(records, by_name, cultures, regions, fetch, encoding):
    """Consume each registered primary read exactly once, including unmapped reads."""
    if encoding == "pairs":
        index = build_index(regions, fetch)
        def match(record, calls, strand):
            return count_region(index.get((record.reference_name, strand)),
                                record.get_aligned_pairs(matches_only=True), calls, record.is_reverse)
    elif encoding == "cigar":
        match = cigar_counter(regions, fetch)
    else:
        raise ValueError("Unknown alignment encoding")
    counts = np.zeros((cultures, len(regions), 2, 6), dtype=np.int64)
    for record in records:
        if record.is_secondary or record.is_supplementary:
            continue
        culture = by_name.pop(record.query_name)
        if record.is_unmapped:
            continue
        hit = match(record, record.query_sequence.upper(), "-" if record.is_reverse else "+")
        if hit is None:
            continue
        gene, coverage, events = hit
        increment = (1, coverage, events, int(events >= 1), int(events >= 2), int(events >= 3))
        counts[culture, gene, 0] += increment
        if record.get_tag("NH") == 1:
            counts[culture, gene, 1] += increment
    if by_name:
        raise ValueError("Some registered reads were missing from the alignments")
    return counts
