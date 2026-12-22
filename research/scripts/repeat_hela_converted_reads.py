"""Reconcile per-base conversions with the number of conversion-bearing reads."""
import csv
import gzip

import numpy as np


def read_conversion_bearing(path, selected):
    """Project native SLAM-DUNK counts at a preselected set of strand-specific regions."""
    keys, records = set(selected), {}
    with gzip.open(path, "rt") as stream:
        rows = csv.DictReader((line for line in stream if not line.startswith("#")), delimiter="\t")
        for row in rows:
            gene = row["Name"].partition(".")[0].partition("_")[0]
            contig = row["Chromosome"].removeprefix("chr")
            key = (gene, "M" if contig == "MT" else contig, row["Strand"],
                   int(row["Start"]), int(row["End"]))
            if key not in keys:
                continue
            counts = tuple(int(row[n]) for n in ("ReadCount", "CoverageOnTs", "ConversionsOnTs",
                                                  "Tcontent", "TcReadCount"))
            if min(counts) < 0 or counts[4] > counts[0] or counts[2] > counts[1]:
                raise ValueError("Invalid native read or base denominator")
            if key in records and records[key] != counts:
                raise ValueError("Conflicting repeated interval")
            records[key] = counts
    if records.keys() != keys:
        raise ValueError("Native read counts missing for selected intervals")
    return np.asarray([records[k] for k in selected], dtype=np.int64)


def conversion_multiplicity(converted_bases, converted_reads, typical, strength=8.):
    """Shrink the ratio toward the training preparation when few converted reads were seen."""
    bases, reads = np.asarray(converted_bases, float), np.asarray(converted_reads, float)
    if (bases.shape != reads.shape or not np.isfinite(bases).all() or not np.isfinite(reads).all()
            or min(bases.min(), reads.min()) < 0 or not np.isfinite(typical) or typical < 1
            or not np.isfinite(strength) or strength < 0):
        raise ValueError("Expected finite nonnegative counts and a positive reference multiplicity")
    estimate = np.divide(bases + strength * typical, reads + strength,
                         out=np.full_like(bases, typical), where=reads + strength > 0)
    return np.maximum(1., estimate)
