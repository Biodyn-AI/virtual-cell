"""Audit both frozen nominations with 95% and 97.5% all-rival intervals, including chemical structure clusters."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_painting_alignment_score import draws, digest
from repeat_painting_production_score import cluster_draws, pattern_weights
from repeat_painting_scaffold_review import resample


def audit(root, suite):
    location = root / "alignment" / suite
    folder = root / suite
    summary = json.loads((location / "scores.json").read_text())
    source = np.load(folder / "inputs.npz")
    truth = np.load(folder / "truth.npz")
    scaffold = (
        pd.read_csv(root / "scaffold/mapping.csv.gz", dtype=str, keep_default_na=False)
        .set_index("id")
        .scaffold
    )
    output = {}
    for site, entry in summary.items():
        path = location / ("matched_site" + site + ".npz")
        if digest(path) != entry["matched_arrays_sha256"]:
            raise ValueError("Held observations changed")
        a = np.load(path)
        ids = a["ids"]
        names = a["methods"].tolist()
        s = site
        idx = {j: i for i, j in enumerate(truth["ids"])}
        ix = [idx[j] for j in ids]
        raw = truth[f"profile{s}"][:, ix, :8]
        rx = pattern_weights(raw, truth[f"plates{s}"])
        source_pos = {j: i for i, j in enumerate(source["ids"])}
        si = [source_pos[j] for j in ids]
        d = 2 if suite == "confirmation_a" else 3 if suite == "confirmation_c" else 9
        donor = pattern_weights(source[f"profile{d}"][:, si], source[f"plates{d}"])
        batch = pattern_weights(raw, truth[f"batches{s}"])
        groups = scaffold.loc[ids].to_numpy()
        loss = np.mean(
            abs(a["predictions"].astype(float) - a["observed"][:, None]), axis=2
        )
        m = loss.mean(0)
        report = {}
        for word in ("alignment_stack", "feature_specific_stack"):
            active = names.index("alignment/" + word)
            # Absolute errors can be orders of magnitude larger than the near-tie
            # contrast. Center before single-precision bootstrap multiplications.
            delta = (loss - loss[:, [active]]).astype("f4")
            rng = np.random.default_rng(21675)
            bb = {
                "compound": draws(delta, rng),
                "receiver_plate": cluster_draws(delta, rx, rng),
                "donor_plate": cluster_draws(delta, donor, rng),
                "receiver_batch": cluster_draws(delta, batch, rng),
                "scaffold": resample(delta, groups, [], 4000, rng),
                "scaffold_receiver_plate": resample(delta, groups, [rx], 4000, rng),
                "scaffold_donor_receiver_plates": resample(
                    delta, groups, [rx, donor], 4000, rng
                ),
                "compound_donor_receiver_plates": resample(
                    delta, ids, [rx, donor], 4000, rng
                ),
            }
            exclude = {active}
            full = np.array([i for i in range(len(names)) if i not in exclude])
            main = int(full[m[full].argmin()])

            def bounds(v):
                q = np.quantile(v, [0.0125, 0.025, 0.975, 0.9875])
                return dict(ci95=q[[1, 2]].tolist(), ci97_5=q[[0, 3]].tolist())

            def paired(indices):
                return {k: bounds(v[:, indices].min(1)) for k, v in bb.items()}

            fixed = {k: bounds(v[:, main]) for k, v in bb.items()}
            halfnames = {
                "fixed_half_project_alignment",
                "alignment/half_global_feature_stack",
            }
            separate = [j for j in full if names[j] not in halfnames]
            runner = min(separate, key=lambda i: m[i])
            report[word] = dict(
                rank=int((m < m[active] - 1e-10).sum() + 1),
                mae=float(m[active]),
                best=names[main],
                best_mae=float(m[main]),
                all_rival_gain=float(m[main] - m[active]),
                all_rival=paired(full),
                fixed_best=fixed,
                excluding_simple_half_blends=dict(
                    best=names[runner],
                    gain=float(m[runner] - m[active]),
                    intervals=paired(separate),
                ),
            )
        output[site] = dict(
            held=len(ids),
            methods=len(names),
            scaffolds=len(set(groups)),
            receiving_plates=len(rx),
            source_plates=len(donor),
            receiving_batches=len(batch),
            candidates=report,
        )
    (location / "full_nominations.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    for s, k in output.items():
        v = k["candidates"]["feature_specific_stack"]
        print(
            s,
            v["rank"],
            v["mae"],
            v["best"],
            v["all_rival_gain"],
            v["all_rival"]["scaffold_donor_receiver_plates"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "suite", choices=["confirmation_a", "confirmation_b", "confirmation_c"]
    )
    a = p.parse_args()
    audit(a.root, a.suite)
