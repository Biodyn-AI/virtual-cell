"""Recount reference opportunities and conversions inside an indexed RNA interval."""

import re


def aligned_segments(start, cigar, query_length):
    """Return half-open reference spans with the corresponding offset into SAM's oriented read."""
    segments = []
    ref = start
    query = 0
    ops = re.findall(r"(\d+)([MIDNSHP=X])", cigar)
    if not ops or "".join(n+op for n,op in ops) != cigar:
        raise ValueError("Invalid CIGAR")
    for length, op in ops:
        n = int(length)
        if op in "M=X":
            segments.append((ref,ref+n,query))
        if op in "M=XDN":
            ref += n
        if op in "M=XIS":
            query += n
    if query != query_length:
        raise ValueError("CIGAR length differs from the original read")
    return segments


def conversion_counts(segments, sequence, fetch, reverse, start, end):
    """Count eligible reference bases and observed conversions, restricted to aligned interval bases."""
    original, converted = ("A","G") if reverse else ("T","C")
    eligible = events = 0
    for low, high, offset in segments:
        left, right = max(start,low), min(end,high)
        if left >= right:
            continue
        bases = fetch(left,right)
        calls = sequence[offset+left-low:offset+right-low]
        if len(bases) != len(calls):
            raise ValueError("Incomplete source sequence or reference span")
        eligible += bases.count(original)
        events += sum(a==original and b==converted for a,b in zip(bases,calls,strict=True))
    return eligible, events
