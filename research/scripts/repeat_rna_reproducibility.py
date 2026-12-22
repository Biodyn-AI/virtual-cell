"""Measure four-hour RNA reproducibility using only the already authorized calibration genes."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import binom
from repeat_dry_mass_score import immutable
from repeat_erk_pulse_source import digest
from repeat_rna_splicing_source import project, calibration_gene
from repeat_rna_splicing_release import counts_fraction, correlation


def binomial_deviation(n, p):
    # For B ~ Binomial(n,p), E|B/n-p| equals twice the positive tail moment.
    return 2 * p * (1 - p) * binom.pmf(np.floor(n * p), n - 1, p)


def split_evidence(sl, su, pred, a, b):
    if set(a) & set(b) or not len(a) or not len(b):
        raise ValueError("Cell or plate groups overlap or are empty")

    def split(ix):
        s = sl[:, ix].sum(axis=1)
        u = su[:, ix].sum(axis=1)
        return counts_fraction(s, u), s + u

    x, m = split(a)
    y, n = split(b)
    full, _ = split([*a, *b])
    use = np.isfinite(x) & np.isfinite(y)

    def mae(v, w):
        return float(np.mean(abs(v[use] - w[use]))) if use.any() else None

    depth = {}
    for minimum in (1, 20, 50, 100):
        subset = (m >= minimum) & (n >= minimum)
        depth[str(minimum)] = {
            "n": int(subset.sum()),
            "split_mae": (
                float(np.mean(np.abs(x[subset] - y[subset]))) if subset.any() else None
            ),
        }
    return {
        "matched_genes": int(use.sum()),
        "split_mae": mae(x, y),
        "forecast_mae_full_matched": mae(full, pred),
        "forecast_mae_against_first": mae(pred, x),
        "forecast_mae_against_second": mae(pred, y),
        "split_spearman": correlation(x[use], y[use]),
        "first_molecules": int(m.sum()),
        "second_molecules": int(n.sum()),
        "minimum_molecules_in_each_half": depth,
    }


def run(root, source):
    from repeat_rna_count_uncertainty import NOMINEE

    reg = json.loads((root / "input_registry.json").read_text())
    forecast = root / "repro/calibration_out_of_fold.npz"
    with np.load(forecast) as z, np.load(root / "inputs/physical_packet.npz") as packet:
        if not np.array_equal(z["ids"], packet["train_ids"]):
            raise ValueError("Calibration gene roster changed")
        sites = z["sites"]
        truth = z["actual"]
        mean = z["values"][:, list(z["names"]).index(NOMINEE)]
        counts = packet["train_counts"]
        genes = packet["train_genes"]
    output = {}
    for site in ("Utrecht", "Boston"):
        use = sites == site
        allowed = set(genes[use])
        if not all(calibration_gene(g) for g in allowed) or len(allowed) != use.sum():
            raise ValueError("Not a calibration gene")
        raw = project(source, site, 4, allowed, ("sl", "su")).reindex(
            genes[use], fill_value=0
        )
        sl, su = raw["sl"].to_numpy(), raw["su"].loc[:, raw["sl"].columns].to_numpy()
        total = (sl + su).sum(axis=1)
        pos = sl.sum(axis=1)
        y = counts_fraction(pos, su.sum(axis=1))
        pred = mean[use]
        if not np.array_equal(y, truth[use]):
            raise ValueError("A physical calibration fraction changed")
        groups = raw["sl"].columns.tolist()
        a = list(range(0, len(groups), 2))
        b = list(range(1, len(groups), 2))
        expected = binomial_deviation(total, (pos + 0.5) / (total + 1))
        bins = {}
        for name, subset in (
            ("all", np.ones(len(y), bool)),
            ("under_50", total < 50),
            ("50_199", (total >= 50) & (total < 200)),
            ("200_999", (total >= 200) & (total < 1000)),
            ("1000_plus", total >= 1000),
        ):
            c = counts[use][subset]
            bins[name] = {
                "n": int(subset.sum()),
                "forecast_mae": (
                    float(np.mean(abs(y[subset] - pred[subset]))) if len(c) else None
                ),
                "expected_binomial_mae": (
                    float(expected[subset].mean()) if len(c) else None
                ),
                "median_early_mature_depths": (
                    [
                        float(np.median(c[:, 0] + c[:, 1])),
                        float(np.median(c[:, 4] + c[:, 5])),
                    ]
                    if len(c)
                    else None
                ),
            }
        info = {
            "groups": groups,
            "split": split_evidence(sl, su, pred, a, b),
            "depth": bins,
        }
        if site == "Utrecht":
            info["individual_plates"] = {
                g: split_evidence(
                    sl, su, pred, [j], [i for i in range(len(groups)) if i != j]
                )
                for j, g in enumerate(groups)
            }
        output[site] = info
        print(site, info["split"]["split_mae"], bins["all"], flush=True)
    immutable(
        root / "repro/calibration_reproducibility.json",
        {
            "plan": digest(root / "repro/calibration_replicate_plan.md"),
            "calibration_forecasts": digest(forecast),
            "physical_sources": reg["sources"],
            "sites": output,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    run(args.root, args.source)
