"""Define the comparator populations for gene-disjoint six-hour RNA forecasts."""

import numpy as np


def comparison_fields(names):
    """Match input availability and same-laboratory calibration for the primary comparison."""
    anchors = {"persistence", "shrunk", "flat", "kinetic", "bric", "bric_absolute", "median"}
    equal, narrower = [], []
    for index, name in enumerate(names):
        if name.startswith("61/site/") or name in anchors:
            equal.append(index)
        if name.startswith(("51/", "61/")) or name in anchors:
            narrower.append(index)
    return {"equal_inputs_and_training": equal, "same_or_narrower": narrower,
            "all_available": list(range(len(names)))}


def distinct_opponents(forecasts, eligible, nominee):
    """An identical vector shares the nominee's score on every possible outcome."""
    matrix = np.asarray(forecasts)
    if matrix.ndim != 2 or nominee not in eligible or len(set(eligible)) != len(eligible):
        raise ValueError("Invalid forecast comparison")
    opponents, aliases = [], []
    for column in eligible:
        if column != nominee:
            group = aliases if np.array_equal(matrix[:, column], matrix[:, nominee]) else opponents
            group.append(column)
    return opponents, aliases
