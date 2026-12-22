"""Audit the sealed rate ablations and their paired error bounds on the held genes."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_erk_pulse_source import digest
from repeat_rna_rate_identity import MODES
from repeat_rna_reference_release import validate
from repeat_rna_splicing_release import chromosomes, counts_fraction, score_banks

NOMINEE = "full/residual/equal_blend"
ALPHA = 0.05 / (59 * 60 * 60)


def bounded_lower(truth, values, nominee, groups, alpha):
    """Hoeffding limit for independent blocks with fixed issued predictions.

    For any measured truth, the width of the paired contrast is at most twice
    the distance between forecasts. Keep the original equal-gene weights when
    aggregating into independent blocks of unequal size.
    """
    half_width = np.abs(values - values[:, [nominee]])
    _, codes = np.unique(groups, return_inverse=True)
    by_block = np.zeros((codes.max() + 1, values.shape[1]))
    np.add.at(by_block, codes, half_width / len(truth))
    errors = np.abs(values - truth[:, None])
    gap = (errors - errors[:, [nominee]]).mean(0)
    return gap - np.sqrt(2 * np.log(1 / alpha) * np.square(by_block).sum(0))


def score(root, parent, annotation):
    dest = root / "kinetic_identity"
    registration = dest / "registration.json"
    frozen = json.loads(registration.read_text())
    path = dest / "issued.npz"
    cert = path.with_suffix(".json")
    receipt = json.loads(cert.read_text())
    if (
        digest(root / "registration.json") != frozen["family59"]
        or digest(dest / "repeat_rna_reference_ablation_plan.md") != frozen["design"]
        or digest(dest / "repeat_rna_rate_identity.py") != frozen["mode_code"]
        or digest(dest / "receiving_implementation.py") != receipt["implementation"]
        or digest(path) != receipt["bank"]
        or digest(registration) != receipt["secondary_registration"]
        or receipt["parent_measurements_opened_at_issuance"]
        or not frozen["closed_receivers"]
    ):
        raise ValueError("Changed registration or issued ablations")
    with (
        np.load(parent / "inputs/physical_packet.npz") as packet,
        np.load(path) as bank,
    ):
        ids = packet["query_ids"]
        sites = packet["query_sites"]
        genes = packet["query_genes"]
        expected = {
            f"{m}/{stage}/{learner}"
            for m in MODES
            for stage in ("residual", "direct")
            for learner in ("extra_trees", "hist_absolute_error", "equal_blend")
        }
        validate(bank, ids, expected)
        names = bank["names"].tolist()
        values = bank["values"]
    idx = names.index(NOMINEE)
    with np.load(root / "parts/joint.npz") as original:
        j = original["names"].tolist().index("joint/joint_known/residual/equal_blend")
        if not np.array_equal(ids, original["ids"]) or not np.array_equal(
            values[:, idx], original["values"][:, j]
        ):
            raise ValueError("Held primary forecast differs from registered nominee")
    # Keep viewing the supplement independent of ongoing production for the earlier assays.
    seal = dest / "forecast_seal.json"
    immutable(
        seal,
        {
            "primary_seal": digest(root / "forecast_seal.json"),
            "registration": digest(registration),
            "bank": digest(path),
            "receipt": digest(cert),
            "inference_specification": digest(dest / "interpreting_the_tail.md"),
            "methods": len(names),
            "queries": len(ids),
        },
    )
    score_banks(parent, annotation, [path], dest, seal, NOMINEE, ALPHA)
    pc = json.loads((root / "public_registry.json").read_text())
    if pc["packet"] != digest(root / "inputs/public_packet.npz"):
        raise ValueError("Different historical coverage")
    with np.load(root / "inputs/public_packet.npz") as p:
        if not np.array_equal(ids, p["query_ids"]):
            raise ValueError("Different coverage row order")
        coverage = p["query_coverage"]
    chrom = chromosomes(annotation)
    records = {}
    for s in ("Utrecht", "Boston"):
        use = sites == s
        with np.load(parent / "held" / (s + ".npz")) as z:
            if not np.array_equal(genes[use], z["genes"]) or str(z["seal"]) != digest(
                parent / "forecast_seal.json"
            ):
                raise ValueError("Different physical counts")
            y = counts_fraction(z["sl"].sum(1), z["su"].sum(1))
        obs = np.isfinite(y)
        v = values[use][obs]
        g = genes[use][obs]
        cov = coverage[use][obs]
        q = {}
        for key, group in (
            ("gene", g),
            ("chromosome", [chrom.get(x, "unmapped") for x in g]),
        ):
            q[key + "_lower"] = dict(
                zip(names, bounded_lower(y[obs], v, idx, group, ALPHA), strict=True)
            )
        q["coverage"] = {}
        for n in range(3):
            mask = cov == n
            q["coverage"][str(n)] = {
                "measured": int(mask.sum()),
                "mae": dict(
                    zip(
                        names, np.abs(v[mask] - y[obs][mask, None]).mean(0), strict=True
                    )
                ),
            }
        records[s] = q
    immutable(
        dest / "conditional_bounds.json",
        {
            "seal": digest(seal),
            "alpha": ALPHA,
            "expected_draws_in_bootstrap_tail": 131072 * ALPHA,
            "primary_ablation": frozen["primary"],
            "primary_nominee": NOMINEE,
            "sites": records,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "annotation"):
        cli.add_argument(name, type=Path)
    p = cli.parse_args()
    score(p.root, p.parent, p.annotation)
