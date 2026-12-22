"""Verify the frozen cross-assay feasibility certificates without an optimizer or held labels."""
import argparse
from decimal import Decimal, localcontext
import gzip
from io import BytesIO
import json
from pathlib import Path

import numpy as np


def check_dual(forecasts, orders, nominee, integer_weights, inverse_alpha):
    """Upper bound the weakest comparison using a fixed nonnegative mixture of competitors."""
    rivals = [i for i in range(forecasts.shape[2]) if i != nominee]
    weights = [int(w) for w in integer_weights]
    if len(rivals) != len(weights) or not any(weights) or any(
        w < 0 or w != original for w, original in zip(weights, integer_weights)
    ):
        raise ValueError("A certificate requires nonnegative integer weights with a positive sum")
    supported = [(i, w) for i, w in zip(rivals, weights) if w]
    with localcontext() as context:
        context.prec = 55
        truth = [[Decimal.from_float(float(value)) for value in row] for row in orders]
        widths_squared = [Decimal(0) for _ in supported]
        summed_maximum = Decimal(0)
        for donor in forecasts:
            probabilities = [[Decimal.from_float(float(value)) for value in donor[:, i]]
                             for i in [nominee, *(j for j, _ in supported)]]
            weighted = [Decimal(0) for _ in truth]
            for col, (_, weight) in enumerate(supported):
                base, other = probabilities[0], probabilities[col + 1]
                # The label-squared term cancels, leaving an affine function of the common drug order.
                bias = sum(b * b - a * a for a, b in zip(base, other))
                slope = [2 * (a - b) for a, b in zip(base, other)]
                deltas = [(bias + sum(x * y for x, y in zip(slope, outcome))) / 3 for outcome in truth]
                widths_squared[col] += (max(deltas) - min(deltas)) ** 2
                weighted = [a + weight * b for a, b in zip(weighted, deltas)]
            summed_maximum += max(weighted)
        penalty = Decimal(0)
        if inverse_alpha:
            factor = Decimal(inverse_alpha).ln() / 2
            penalty = sum(w * (s * factor).sqrt() for (_, w), s in zip(supported, widths_squared))
        return (summed_maximum - penalty) / (len(forecasts) * sum(weights))


def verify(root):
    evidence = json.loads(gzip.decompress((root / "repeat_three_drug_assay_feasibility.json.gz").read_bytes()))
    with np.load(BytesIO(gzip.decompress((root / "repeat_three_drug_assay_forecasts.npz.gz").read_bytes()))) as packets:
        forecasts = packets["values"].reshape(-1, 3, len(packets["names"]))
        nominee = packets["names"].tolist().index("proposed/assay_pathway")
        for lab in ("Broad", "Sanger"):
            panel = forecasts[(packets["site"] == lab) & packets["exact"]]
            for name, inverse_alpha in (("registered_bound", 20 * 112 * 113), ("ordinary_gain", 0)):
                certificate = evidence[name][lab]
                bound = check_dual(panel, evidence["orders"], nominee, certificate["comparator_integer_weights"], inverse_alpha)
                outward = Decimal(certificate["certificate_numerator"]) / Decimal(certificate["certificate_denominator"])
                if bound > outward or outward - bound > Decimal("1e-10"):
                    raise ValueError(f"{lab} {name} differs from the archived dual certificate")
                print(lab, name, bound)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    verify(parser.parse_args().results)
