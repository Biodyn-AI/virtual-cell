"""Restore the component of a tapered H1 intervention parallel to its donor forecast."""

import argparse
from pathlib import Path

import numpy as np

from competitive_arc_reference import digest
from competitive_crispri import dump, load


def restore(control, original, tapered, donor):
    """Restore the lost least-squares projection, with a zero coefficient for an opposing donor."""
    direction = np.asarray(donor, dtype=float) - control
    removed = np.asarray(original, dtype=float) - tapered
    if direction.shape != removed.shape or direction.ndim != 2 or len(control) != direction.shape[1]:
        raise ValueError("The donor and expression matrices have different axes")
    numerator = np.einsum("ij,ij->i", removed, direction)
    denominator = np.einsum("ij,ij->i", direction, direction)
    coefficient = np.divide(
        np.maximum(numerator, 0), denominator, out=np.zeros_like(numerator), where=denominator > 0
    )
    return np.maximum(0, tapered + coefficient[:, None] * direction).astype(np.float32)


def qualifies(proposal, original):
    return (
        all(proposal[k] > original[k] for k in ("precision", "aggregate", "pds"))
        and proposal["mae"] < original["mae"]
        and proposal["des"] >= original["des"]
    )


def freeze(parent, taper, donors, plan, out):
    joint = parent / "derived/joint-means.npz"
    centered = donors / "derived/centered-means.npz"
    bank = taper / "means.npz"
    donor_register = load(donors / "workspace/results/competitive_de_rank_joint_frozen.json.gz")
    if (
        digest(joint) != load(parent / "receipts/seal.json.gz")["sha256"]
        or digest(centered) != donor_register["centered_source_sha256"]
        or digest(bank) != load(taper / "seal.json.gz")["sha256"]
    ):
        raise ValueError("The source predictions changed")
    with np.load(joint) as old, np.load(bank) as shrink, np.load(centered) as donor:
        for key in ("genes", "control", "validation_targets"):
            if not np.array_equal(old[key], donor[key]) or not np.array_equal(old[key], shrink[key]):
                raise ValueError("A source uses different targets, genes or control means")
        frozen = {k: old[k] for k in ("genes", "control", "validation_targets", "validation_counts")}
        frozen["validation_projected"] = restore(
            old["control"],
            old["validation_signed25"],
            shrink["validation_abundant"],
            donor["validation_centered"],
        )
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "means.npz"
    np.savez_compressed(destination, **frozen)
    dump(
        out / "seal.json.gz",
        dict(
            sha256=digest(destination),
            joint_sha256=digest(joint),
            taper_sha256=digest(bank),
            donor_sha256=digest(centered),
            plan_sha256=digest(plan),
            fixed_methods=["projected_empirical"],
            validation_only=True,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent", "taper", "donors", "plan", "out"):
        cli.add_argument(arg, type=Path)
    freeze(**vars(cli.parse_args()))
