"""Reproduce the two drug-ordering studies and their fixed blend from compact row-level files."""
import argparse
import gzip
import io
import json
from pathlib import Path

import numpy as np


def compare(predictions, outcomes, nominee, seed, draws=16384):
    if (outcomes.ndim != 2 or outcomes.shape[1] != 3 or predictions.ndim != 3
            or predictions.shape[:2] != outcomes.shape or not np.isfinite(outcomes).all()
            or not np.isfinite(predictions).all() or len(outcomes) == 0):
        raise ValueError("A score requires complete, ordered drug triples for every donor")
    left = outcomes[:, [0, 0, 1]]
    right = outcomes[:, [1, 2, 2]]
    labels = (left < right).astype(float) + 0.5 * (left == right)
    losses = (predictions - labels[:, :, None]) ** 2
    by_donor = losses.mean(axis=1)
    means = by_donor.mean(axis=0)
    rivals = np.arange(len(means)) != nominee
    rng = np.random.default_rng(seed)
    n = len(outcomes)
    gains = []
    # The three pairs share a donor. The best comparator may change on each draw.
    for start in range(0, draws, 128):
        counts = rng.multinomial(n, np.full(n, 1 / n), min(128, draws-start))
        sampled = counts @ by_donor / n
        gains.extend(sampled[:, rivals].min(axis=1) - sampled[:, nominee])
    return dict(brier=means, pair_brier=losses.mean(axis=0).T,
                strongest_gain_95=np.quantile(gains, [0.025, 0.975]))


def verify(inputs, summaries):
    with gzip.open(summaries, "rt") as source:
        grades = json.load(source)
    checked = {}
    with gzip.open(inputs, "rb") as rows, np.load(io.BytesIO(rows.read()), allow_pickle=False) as banks:
        for report in grades["comparisons"]:
            prefix = report["panel"]
            roster = ((banks[prefix+"_sites"] == report["site"])
                      & np.isfinite(banks[prefix+"_target"]).all(axis=1))
            if report["identical_model"]:
                roster &= banks[prefix+"_exact"]
            if int(roster.sum()) != report["n"]:
                raise ValueError("Different receiving donor roster")
            names = banks[prefix+"_names"].tolist()
            if names != report["names"]:
                raise ValueError("Different competitor ordering")
            actual = compare(banks[prefix+"_predictions"][roster], banks[prefix+"_target"][roster],
                             names.index(report["nominee"]), report["seed"])
            for key, values in actual.items():
                np.testing.assert_allclose(values, report[key], rtol=0, atol=2e-13)
            checked[(prefix, report["site"], report["identical_model"])] = len(names)
    return checked


if __name__ == "__main__":
    results = Path(__file__).resolve().parents[1] / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=results / "repeat_three_drug_crossed_rows.npz.gz")
    parser.add_argument("--summaries", type=Path, default=results / "repeat_three_drug_crossed_scores.json.gz")
    args = parser.parse_args()
    for setting, methods in verify(args.inputs, args.summaries).items():
        print(*setting, methods)
