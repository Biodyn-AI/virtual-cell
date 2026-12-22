"""Align strictly reference-free oxygen forecasts to the paired physical specimens."""

import numpy as np


def reference_free_on_paired_ids(
    paired_ids, population_ids, names, population_forecasts
):
    if len(set(population_ids)) != len(population_ids) or len(set(paired_ids)) != len(
        paired_ids
    ):
        raise ValueError("Duplicate physical specimen in issued bank")
    if population_forecasts.shape != (len(names), len(population_ids)):
        raise ValueError("The population bank does not match its IDs and methods")
    positions = {specimen: j for j, specimen in enumerate(population_ids)}
    if set(paired_ids) - positions.keys():
        raise ValueError("Missing physical specimen in population field")
    return [f"without_reference/{name}" for name in names], np.take(
        population_forecasts, [positions[key] for key in paired_ids], axis=1
    )
