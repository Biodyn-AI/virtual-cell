"""Measure the value of assigning a nomination list to the correct patient."""

import argparse
import json
from pathlib import Path

import numpy as np
from organoid_fitness_score import patient_means
from organoid_nomination import membership, targets
from organoid_nomination_benchmark import endpoints, save, source, trained


def mismatch(nominations, label, tissues):
    # Matrix rows name the patient supplying the prediction; columns supply the outcome.
    cross = nominations @ label.T
    expected_groups = {}
    for name, strata in [("all_patients", np.zeros(len(cross))), ("matched_tissue", tissues)]:
        groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
        groups = [g for g in groups if len(g) > 1]
        if not groups:
            continue
        matched = []
        unmatched = []
        null = np.zeros(4000)
        rng = np.random.default_rng(2306)
        for g in groups:
            block = cross[np.ix_(g, g)]
            diagonal = np.diag(block)
            matched.extend(diagonal)
            unmatched.extend((block.sum(axis=0) - diagonal) / (len(g) - 1))
            indices = np.argsort(rng.random((len(null), len(g))), axis=1)
            null += block[indices, np.arange(len(g))].sum(1)
        matched = np.asarray(matched)
        unmatched = np.asarray(unmatched)
        null /= len(matched)
        delta = matched - unmatched
        w = rng.multinomial(len(delta), [1 / len(delta)] * len(delta), 4000) / len(delta)
        expected_groups[name] = {
            "patients_with_comparator": len(delta),
            "actual": float(matched.mean()),
            "expected_other_patient": float(unmatched.mean()),
            "gain": float(delta.mean()),
            "patient_delta_95": np.quantile(w @ delta, [0.025, 0.975]).tolist(),
            "one_sided_permutation_p": float(
                (1 + (null >= matched.mean() - 1e-6).sum()) / (len(null) + 1)
            ),
        }
    return expected_groups


def run(args):
    d = source(args.folder, held_queries=True)
    fit = json.loads(args.fit.read_text())
    axis = d["axis"]
    outcome = patient_means(np.load(args.folder / "org_truth.npy"), d["held"], d["hids"])
    old = {}
    for arm in ("rna", "pilot"):
        with np.load(args.folder / ("org_" + arm + ".npz")) as f:
            i = f["methods"].tolist().index("variance_adaptive_stack")
            old[arm] = patient_means(f["predictions"][i], d["held"], d["hids"])
    out = {}
    for arm, task, bank, ref, sd in trained(d, np.arange(len(d["x"])), d["qh"], d["qt"], d["qp"], axis):
        s, k = endpoints(len(axis))[task]
        truth = targets(outcome, ref, sd, s, k)
        chosen = fit["selected"][arm][task]
        score = (ref - old[arm]) / sd if s else ref - old[arm]
        values = {
            "new_candidate": bank[chosen],
            "old_point_model": score,
            "gene_frequency": bank["gene_frequency"],
        }
        out.setdefault(arm, {})[task] = {
            n: mismatch(membership(v, 96), truth, d["qt"]) for n, v in values.items()
        }
    save(args.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "fit", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
