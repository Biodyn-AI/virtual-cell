"""Compare physical NCI assay plates at the binary three-dose signal-loss endpoint."""

import hashlib
from collections import Counter
from statistics import median


def plate_repeats(curve, measurements, doses):
    """Keep distinct plate and study IDs as physical sampling units."""
    medians = {plate: {d: median(v) for d, v in raw.items()} for plate, raw in measurements.items()}
    pooled = [median([values[d] for values in medians.values() if d in values]) for d in doses]
    complete = [p for p, values in medians.items() if all(d in values for d in doses)]
    classes = {p: min(medians[p][d] for d in doses) < 0 for p in complete}
    by_study = {}
    for (study, _), event in classes.items():
        by_study.setdefault(study, Counter())[event] += 1
    n = len(complete)
    positive = sum(classes.values())
    pairs = n * (n - 1) // 2
    discordant = positive * (n - positive)
    within_pairs = sum(c.total() * (c.total() - 1) // 2 for c in by_study.values())
    within_discordant = sum(c[True] * c[False] for c in by_study.values())
    halves = None
    if n >= 2:
        # Use equal halves so neither side benefits from extra repeat plates.
        ordered = sorted(complete, key=lambda p: hashlib.sha256(repr((curve, *p)).encode()).digest())
        equal = n // 2
        halves = [int(min(median([medians[p][d] for p in group]) for d in doses) < 0)
                  for group in (ordered[:equal], ordered[equal:2 * equal])]
    return {
        "total_plates": len(medians), "complete_plates": n, "positive_plates": positive,
        "all_plate_class": int(min(pooled) < 0), "halves": halves,
        "discordance": discordant / pairs if pairs else None,
        "within_studies": {"pairs": within_pairs, "discordant": within_discordant},
        "between_studies": {"pairs": pairs - within_pairs, "discordant": discordant - within_discordant},
    }
