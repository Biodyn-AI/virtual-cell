"""Score MCF10A metabolic dependency using two donor responses and two biomass-loss fractions."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


def predict(coefficients, mcf7_log2, cal120_log2, human2_loss, context_loss):
    if not all(math.isfinite(v) for v in (mcf7_log2, cal120_log2, human2_loss, context_loss)):
        raise ValueError("All four inputs must be finite")
    if not (0 <= human2_loss <= 1 and 0 <= context_loss <= 1):
        raise ValueError("Biomass-loss fractions must be between zero and one")
    output = {}
    for method in ("donor_only", "donor_plus_flux_balance"):
        folds = []
        # The fit labeled CAL-120 trained on CAL-120 outcomes with MCF7 as input, and conversely.
        for cell, donor_log2 in (("CAL-120", mcf7_log2), ("MCF7", cal120_log2)):
            fit = coefficients[method][cell]
            features = [-donor_log2] if method == "donor_only" else [-donor_log2, human2_loss, context_loss]
            if not len(features) == len(fit["center"]) == len(fit["scale"]) == len(fit["coefficients"]) - 1:
                raise ValueError("Frozen coefficients must match the donor and biomass features")
            logit = fit["coefficients"][0] + sum(
                slope * ((value - center) / scale)
                for value, slope, center, scale in zip(features, fit["coefficients"][1:], fit["center"], fit["scale"])
            )
            exp_tail = math.exp(-abs(logit))
            folds.append(1 / (1 + exp_tail) if logit >= 0 else exp_tail / (1 + exp_tail))
        output[method] = mean(folds)
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mcf7-log2", type=float, required=True, help="Normalized day-35 over day-0 donor log2 ratio")
    cli.add_argument("--cal120-log2", type=float, required=True, help="Normalized vehicle day-35 over day-0 donor log2 ratio")
    cli.add_argument("--human2-loss", type=float, required=True, help="Fractional biomass loss in Human2")
    cli.add_argument("--context-loss", type=float, required=True, help="Fractional biomass loss in Huijer's MCF10A model")
    args = cli.parse_args()
    table = Path(__file__).resolve().parents[1] / "results/metabolic_fitness_coefficients.json"
    coefficients = json.loads(table.read_text())
    print(json.dumps(predict(coefficients, args.mcf7_log2, args.cal120_log2, args.human2_loss, args.context_loss), indent=2))
