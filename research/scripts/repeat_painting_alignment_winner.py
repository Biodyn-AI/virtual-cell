"""Audit the fixed alignment stack and sensitivity to crossed donor/recipient plate clustering."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_painting_production_score import cluster_draws, pattern_weights
from repeat_painting_alignment_score import draws, digest


def crossed(loss, groups, rng, iterations=3000):
    """Resample physical plates in each laboratory and chemicals multiplicatively.

    A chemically repeated donor or receiver contributes fractional membership
    to each of its captured plates. Original measured effects remain fixed.
    """
    out = []
    n = len(loss)
    supports = [(m.astype("f4"), np.repeat(1 / len(m), len(m))) for m in groups]
    for _ in range(iterations // 50):
        weights = rng.multinomial(n, np.repeat(1 / n, n), size=50).astype("f4")
        for m, p in supports:
            weight = rng.multinomial(len(m), p, size=50).astype("f4") @ m
            weights *= weight
        total = weights.sum(1)
        ok = total > 0
        out.append((weights[ok] @ loss) / total[ok, None])
    return np.concatenate(out)


def evaluate(root, suite):
    location = root / "alignment" / suite
    src = root / suite
    table = json.loads((location / "scores.json").read_text())
    source = np.load(src / "inputs.npz")
    truth = np.load(src / "truth.npz")
    results = {}
    for site, entry in table.items():
        file = location / ("matched_site" + site + ".npz")
        if digest(file) != entry["matched_arrays_sha256"]:
            raise ValueError("Frozen score inputs changed")
        a = np.load(file)
        idx = {k: i for i, k in enumerate(truth["ids"])}
        ix = [idx[k] for k in a["ids"]]
        raw = truth["profile" + site][:, ix, : a["observed"].shape[1]]
        cluster = pattern_weights(raw, truth["plates" + site])
        batch = pattern_weights(raw, truth["batches" + site])
        donor_groups = []
        for d in (
            (2,)
            if suite == "confirmation_a"
            else (9,) if suite in ("nuclear", "confirmation_b") else (2, 3)
        ):
            pos = {k: i for i, k in enumerate(source["ids"])}
            row = [pos[k] for k in a["ids"]]
            donor_groups.append(
                pattern_weights(source[f"profile{d}"][:, row], source[f"plates{d}"])
            )
        loss = np.mean(abs(a["predictions"] - a["observed"][:, None]), axis=2)
        names = a["methods"].tolist()
        candidate = names.index("alignment/alignment_stack")
        primary = names.index("coupled_shape")
        mu = loss.mean(0, dtype="f8")
        rng = np.random.default_rng(41133)
        draws_by = {
            "compound": draws(loss, rng),
            "receiving_plate": cluster_draws(loss, cluster, rng),
            "receiving_batch": cluster_draws(loss, batch, rng),
            "compound_and_all_labs_plates": crossed(
                loss, [cluster, *donor_groups], rng
            ),
        }
        sets = {
            "everything_except_stack": [i for i in range(len(names)) if i != candidate],
            "except_fixed_half_containing_stack": [
                i
                for i, n in enumerate(names)
                if i != candidate and n != "fixed_half_project_alignment"
            ],
            "all_original": [
                i
                for i, n in enumerate(names)
                if not n.startswith("alignment/")
                and n != "fixed_half_project_alignment"
            ],
            "all_new_only": [
                i
                for i, n in enumerate(names)
                if n.startswith("alignment/") and i != candidate
            ],
            "coupled_shape": [primary],
        }
        ci = lambda x: np.quantile(x, [0.025, 0.975]).tolist()
        rivals = {}
        for category, i in sets.items():
            w = min(i, key=lambda j: mu[j])
            rivals[category] = dict(
                best=names[w],
                gain=float(mu[w] - mu[candidate]),
                reselected={
                    k: ci(v[:, i].min(1) - v[:, candidate]) for k, v in draws_by.items()
                },
                fixed={k: ci(v[:, w] - v[:, candidate]) for k, v in draws_by.items()},
            )
        others = [
            i
            for i, n in enumerate(names)
            if not n.startswith(("coupled_", "nuclear_coupled_"))
            and n != "fixed_half_project_alignment"
        ]
        d = draws_by["compound_and_all_labs_plates"]
        results[site] = dict(
            candidate=names[candidate],
            mae=float(mu[candidate]),
            rivals=rivals,
            compound_and_all_labs_plates_ci_for_original=ci(
                d[:, others].min(1) - d[:, primary]
            ),
            receiving_plates=len(cluster),
            receiving_batches=len(batch),
            donor_plates=[len(m) for m in donor_groups],
        )
    (location / "winner.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "suite", choices=["production", "nuclear", "confirmation_a", "confirmation_b"]
    )
    a = p.parse_args()
    evaluate(a.root, a.suite)
