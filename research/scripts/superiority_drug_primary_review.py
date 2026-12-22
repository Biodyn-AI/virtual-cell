"""Align the frozen multi-panel drug forecasts to the authors' independently read AUCs."""

import argparse
import json
from pathlib import Path
import numpy as np
from superiority_drug_data import source_matrix
from superiority_drug_review import compare, original_values, read_bank
from multitask_drug import checksum


def run(reference, study):
    out = study / "primary"
    panels = ("supervised_cv", "supervised_train", "qr")
    from itertools import product

    files = [
        out / n / ("combined_" + k + ".npz")
        for n, k in product(panels, ("full", "copula"))
    ]
    receipt = {str(path.relative_to(out)): checksum(path) for path in files}
    (out / "complete_seal.json").write_text(json.dumps(receipt, indent=2) + "\n")
    for split in ("fresh", "reserve"):
        primary = out / "supervised_cv"
        q = np.load(primary / (split + ".npz"))
        patients = q["patients"]
        targets = q["targets"]
        truth = source_matrix(
            reference, study, "prism", q["assay_ids"].tolist(), targets
        ).to_numpy()
        np.savez_compressed(
            primary / (split + "_truth.npz"),
            patients=patients,
            targets=targets,
            Y=truth,
        )
        raw = original_values(reference, study, "prism", primary, split)
        valid = np.ones(len(patients), bool)
        combined = {}
        single_from_same = {}
        for name in panels:
            query = np.load(out / name / (split + ".npz"))
            np.testing.assert_array_equal(patients, query["patients"])
            np.testing.assert_array_equal(targets, query["targets"])
            valid &= np.isfinite(query["X"]).sum(axis=1) >= 12
            bank = read_bank(out / name / "combined_full.npz", patients, targets)
            bank.update(
                read_bank(out / name / "combined_copula.npz", patients, targets)
            )
            if name == "supervised_cv":
                single_from_same = bank.copy()
            combined.update(
                {name + "/" + k: v.astype("float32") for k, v in bank.items()}
            )
        single = compare(
            {k: v[valid] for k, v in single_from_same.items()},
            truth[valid],
            q["tissues"][valid],
            "adapted_copula",
        )
        common = compare(
            {k: v[valid] for k, v in combined.items()},
            truth[valid],
            q["tissues"][valid],
            "supervised_cv/adapted_copula",
        )
        # Account for individual pilots and lineage in the final, identically fitted estimator.
        ablation = read_bank(primary / "inference_ablation.npz", patients, targets)
        ok = valid & np.isfinite(truth).any(axis=1)
        losses = {
            k: np.nanmean(abs(v[ok] - truth[ok]), axis=1) for k, v in ablation.items()
        }
        rng = np.random.default_rng(625)
        draws = rng.integers(ok.sum(), size=(5000, ok.sum()))
        changes = {
            k: dict(
                mae=float(v.mean()),
                gain_over_disabled=float((v - losses["matched"]).mean()),
                ci95=np.quantile(
                    (v - losses["matched"])[draws].mean(axis=1), [0.025, 0.975]
                ).tolist(),
            )
            for k, v in losses.items()
        }
        record = dict(
            original=raw,
            same_input=single,
            cross_panel=common,
            ablation=changes,
            enrolled=len(valid),
            pilot_eligible=int(valid.sum()),
            positive_auc_fraction=float(
                np.nanmean(np.where(np.isfinite(truth[ok]), truth[ok] > 1, np.nan))
            ),
        )
        if split == "reserve":
            old = study / "prism"
            prior = read_bank(old / "reserve_frozen.npz", patients, targets)
            comparison = {
                "primary_adapted": single_from_same["adapted_copula"],
                "primary_conventional": single_from_same["conventional_stack"],
                "ctrp_adapted": prior["robust_stack"],
                "ctrp_conventional": prior["conventional_stack"],
            }
            record["same_people_input_source"] = compare(
                {k: v[valid] for k, v in comparison.items()},
                truth[valid],
                q["tissues"][valid],
                "primary_adapted",
            )
        (out / (split + "_scores.json")).write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        print(
            split,
            single["donors"],
            single["candidate_mae"],
            single["best"],
            single["best_mae"],
            single["ci95"],
            common["best"],
            common["best_mae"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("study", type=Path)
    a = p.parse_args()
    run(a.reference, a.study)
