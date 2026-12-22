"""Reconstruct competing definitions of a reported RNA conversion ratio."""
import numpy as np


def reported_ratios(counts):
    """Return read- and base-level proportions, preserving undefined denominators."""
    counts = np.asarray(counts)
    if counts.ndim != 2 or counts.shape[1] != 5 or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Expected read, base, event and converted-read counts")
    reads, covered, events, one, two = counts.T
    if (one > reads).any() or (two > one).any() or (events < one+two).any() or (events > covered).any():
        raise ValueError("Read and base conversion counts are inconsistent")
    fields = {}
    for label, numerator, denominator in (
            ('one_converted_read', one, reads), ('two_converted_read', two, reads),
            ('converted_base', events, covered)):
        fields[label] = np.divide(numerator, denominator, where=denominator > 0,
                                  out=np.full(len(reads), np.nan))
        fields['percent/'+label] = 100*fields[label]
    return fields
