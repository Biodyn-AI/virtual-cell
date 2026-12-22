"""Read only authorized physical drug wells without converting held response fields."""

import csv
import gzip
import math
from collections import defaultdict


def selected_wells(path, selected):
    requested = defaultdict(set)
    for family, drug, dose in selected:
        requested[family, drug].add(dose)
    found = defaultdict(list)
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != ["family", "drug", "dose", "viability"]:
            raise ValueError("Unexpected measured viability table")
        for family, drug, raw_dose, raw_response in reader:
            allowed = requested.get((family, drug))
            if allowed is None:
                continue
            dose = float(raw_dose)
            if dose not in allowed:
                # The roster uses a different CSV reader. Reconcile only the last
                # machine-precision digits and require a unique physical dose.
                matched = [value for value in allowed if abs(value - dose) <= 8 * math.ulp(dose)]
                if not matched:
                    continue
                if len(matched) != 1:
                    raise ValueError("Ambiguous physical concentration")
                dose = matched[0]
            response = float(raw_response)
            if math.isfinite(response):
                found[family, drug, dose].append(response)
    return {key: sorted(replicates) for key, replicates in found.items()}
