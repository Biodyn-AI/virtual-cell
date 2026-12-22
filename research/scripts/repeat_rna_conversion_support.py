"""Identify a common set of strand-specific conversion sites in two human RNA annotations."""


def common_conversion_sites(sequence, first, second, strand):
    """Count eligible reference sites if their positions agree exactly in both intervals.

    Inputs use the same chromosome and zero-based, half-open coordinates. SLAM-seq
    conversion counts refer to reference T on the positive strand and reference A
    on the negative strand. Per-library coverage, SNP filtering and read chemistry
    still belong to the individual assays.
    """
    if strand not in ("+", "-"):
        raise ValueError("Expected an oriented transcript")
    if any(not 0 <= lo < hi <= len(sequence) for lo, hi in (first, second)):
        raise ValueError("Invalid half-open genomic interval")
    lo = max(first[0], second[0])
    hi = min(first[1], second[1])
    if hi <= lo:
        return 0
    base = b"T" if strand == "+" else b"A"
    # The intervals agree precisely when the portions outside their intersection
    # contain no eligible site. Equal total site counts alone are insufficient.
    if sequence.count(base, min(first[0], second[0]), lo):
        return 0
    if sequence.count(base, hi, max(first[1], second[1])):
        return 0
    return sequence.count(base, lo, hi)
