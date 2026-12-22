"""Paired uncertainty for a fixed equal blend and same-input empirical forecast."""
import argparse
import json
from pathlib import Path

import numpy as np

from daughter_competing_hazards import predict
from daughter_fates import HORIZONS, joint, prepare
from daughter_ordered_forecast import FIRST_CLOCKS, ordered
from daughter_reporter_history import eligible
from lineage_clock import load
from rb_independent_division import digest

MEASURES = ("four_state_brier_mean_2_4_6_8h", "mitosis_brier_6h")
ARMS = ("withdrawal", "MEKi", "CDK46i")
MODE = "paired_velocity"
REPLICATES = 10_000
SEED = 27112026


def cluster_totals(rows, loss_differences):
    ids, cell = np.unique([r["id"] for r in rows], return_inverse=True)
    hour = np.array([FIRST_CLOCKS.index(r["hour"]) for r in rows])
    counts = np.zeros((len(ids), len(FIRST_CLOCKS)), dtype=int)
    losses = np.zeros((*counts.shape, len(MEASURES)))
    np.add.at(counts, (cell, hour), 1)
    np.add.at(losses, (cell, hour), loss_differences)
    return losses, counts


def weighted_gains(multiplicity, losses, counts):
    # Each daughter has one multiplicity for all its visits and both methods.
    # Each visit then has equal weight regardless of its number of daughters.
    denominators = multiplicity @ counts
    if np.any(denominators == 0):
        raise ValueError("A replicate has no daughters at an evaluated clock")
    numerators = (multiplicity @ losses.reshape(len(losses), -1)).reshape(len(multiplicity), *losses.shape[1:])
    return np.mean(numerators / denominators[:, :, None], axis=1)


def briers(pred, outcomes):
    six = HORIZONS.index(6)
    joint_losses = np.square(pred - outcomes).sum(axis=2).mean(axis=1)
    mitosis = np.square(pred[:, six, 1] - outcomes[:, six, 1])
    return np.column_stack((joint_losses, mitosis))


def interval(point, draws):
    bounds = np.quantile(draws, [.025, .975], axis=0)
    return {key: {"gain": float(point[i]), "percentile_95": bounds[:, i].tolist()}
            for i, key in enumerate(MEASURES)}


def run(workbook, donors, fits, previous):
    frozen, model, official = load(donors), load(fits), load(previous)
    if model["donor_sha256"] != digest(donors) or official["fits_sha256"] != digest(fits):
        raise ValueError("Frozen model provenance differs")
    arms = prepare(workbook, FIRST_CLOCKS)
    output = {}
    draws, points = [], []
    seeds = np.random.SeedSequence(SEED).spawn(len(ARMS))
    for arm, seed in zip(ARMS, seeds):
        rows = eligible(arms[arm], True)
        donor = [r for name, group in frozen["donors"].items() if name != arm for r in group]
        baseline = joint(donor, rows, MODE)
        direct, _ = predict(rows, MODE, model["fits"][arm][MODE])
        blend = .5 * (ordered(direct) + baseline)
        observed = np.eye(4)[[r["fates"] for r in rows]]
        baseline_losses, blend_losses = briers(baseline, observed), briers(blend, observed)
        losses, counts = cluster_totals(rows, baseline_losses - blend_losses)
        n = len(counts)
        point = weighted_gains(np.ones((1, n)), losses, counts)[0]
        clocks = np.array([r["hour"] for r in rows])
        official_arm = official["arms"][arm][MODE]["primary"]["methods"]
        scores = {}
        for name, values in (("neighbors", baseline_losses), ("equally_weighted", blend_losses)):
            scores[name] = np.mean([values[clocks == h].mean(0) for h in FIRST_CLOCKS], axis=0).tolist()
            ref = official_arm[name]
            np.testing.assert_allclose(scores[name], [ref["joint_mean"],ref["horizons"]["6"]["mean"]["mitosis"]], rtol=0, atol=1e-10)
        # Multinomial multiplicities exactly reproduce drawing n daughters with replacement.
        rng = np.random.default_rng(seed)
        sampled = []
        for _ in range(REPLICATES // 100):
            weights = rng.multinomial(n, np.full(n, 1/n), size=100)
            sampled.append(weighted_gains(weights, losses, counts))
        sampled = np.concatenate(sampled)
        output[arm] = {"daughters": n, "landmarks": len(rows), "per_clock": counts.sum(0).tolist(),
                       "scores": scores, "paired": interval(point, sampled)}
        draws.append(sampled)
        points.append(point)
    return {"model": MODE,"positive_gain": "neighbor Brier minus equal blend Brier", "clocks_h": FIRST_CLOCKS,
            "replicates": REPLICATES, "seed": SEED, "resampling": "independent daughters within each intervention; repeated landmarks travel together; equal arms and clocks",
            "outcomes_in_score_order": MEASURES, "arms": output, "equal_arm_paired": interval(np.mean(points,axis=0),np.mean(draws,axis=0)),
            "source_sha256": {p.name: digest(p) for p in (workbook, donors, fits, previous)}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("workbook", "donors", "fits", "previous", "output"):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    a.output.write_text(json.dumps(run(a.workbook, a.donors, a.fits, a.previous), indent=2, sort_keys=True) + "\n")
