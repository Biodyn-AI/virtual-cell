"""Estimate optional iPSC fractions using independent, physically mixed isotope standards."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_data import permitted_genes
from repeat_turnover_sparse_source import save_json, save_npz


def apply_standards(pair, calibration):
    if calibration["sequence"].dtype.kind not in ("U", "S"):
        raise ValueError(
            "Mixture calibration requires the peptide sequence, not a numerical scale"
        )
    lookup = {
        (s, z): i
        for i, (s, z) in enumerate(zip(calibration["sequence"], calibration["charge"]))
    }
    if len(lookup) != len(calibration["charge"]):
        raise ValueError("Duplicated pure isotope standard identity")
    indices = np.array(
        [lookup.get((s, z), -1) for s, z in zip(pair["sequence"], pair["charge"])],
        dtype=int,
    )
    matched = indices >= 0
    signal = 1 - pair["timed_m0"][matched] / pair["baseline_m0"][matched]
    out = {k: pair[k] for k in ("gene", "sequence", "charge", "old")}
    out["matched"] = matched
    for target, source in (("pure_old", "pure_standard"), ("half_old", "half_blend")):
        out[target] = pair["old"].copy()
        out[target][matched] = 1 - signal / calibration[source][indices[matched]]
    return out


def agreement(panel):
    from scipy.stats import spearmanr

    valid = np.isfinite(panel["original_bounded"]).all(1)
    scopes = {
        "all_observed_pairs": valid,
        "standard_in_both_series": valid & (panel["matched"] > 0).all(1),
        "two_standard_backbones_in_both": valid & (panel["matched"] >= 2).all(1),
    }
    out = {}
    for subgroup, mask in scopes.items():
        cell = {"genes": int(mask.sum())}
        for method in ("original_bounded", "pure_bounded", "half_bounded"):
            x, y = panel[method][mask].T
            if len(x):
                cell[method] = {
                    "mean_absolute_difference": float(np.mean(abs(x - y))),
                    "spearman": float(spearmanr(x, y).statistic)
                    if len(np.unique(x)) > 1 and len(np.unique(y)) > 1
                    else None,
                }
        out[subgroup] = cell
    return out


def project(root, study, state, stage):
    site = "colorado" if state == "normal" else "colorado_diff"
    allowed = permitted_genes(study, site, stage)
    early_path = study / f"{site}_blind.npz"
    with np.load(early_path) as blind:
        genes = blind["gene"]
        samples = blind["physical"]
        if not np.array_equal(samples, ["series1", "series2"]):
            raise ValueError("Incompatible Colorado physical axis")
    hour = 6 if stage == "early" else 24
    scale = root / "known_mixture/calibrators_by_precursor.npz"
    folder = study / "sensitivity/physical_mixture_scale"
    folder.mkdir(parents=True, exist_ok=True)
    by_sample = []
    source_sha = {}
    with np.load(scale) as calibration:
        for i, sample in enumerate(samples, 1):
            precursor = root / stage / state / f"paired_{hour}h_series{i}.npz"
            with np.load(precursor) as pair:
                if allowed is not None and not set(pair["gene"]) <= allowed:
                    raise ValueError(
                        "Unauthorized gene in time-course standards projection"
                    )
                frame = pd.DataFrame(apply_standards(pair, calibration))
            frame = frame[frame.gene.isin(genes)]
            source_sha[precursor.name] = digest(precursor)
            # Collapse multiple charge states of each peptide before giving
            # independent sequences equal weight for each physical gene sample.
            seq = frame.groupby(["gene", "sequence"]).agg(
                original=("old", "median"),
                pure=("pure_old", "median"),
                half=("half_old", "median"),
                matched=("matched", "any"),
            )
            summary = seq.groupby(level="gene").agg(
                original=("original", "median"),
                pure=("pure", "median"),
                half=("half", "median"),
                matched=("matched", "sum"),
                peptides=("pure", "count"),
            )
            by_sample.append(summary.reindex(genes))
    out = {"ids": genes, "physical": samples}
    for k in ("original", "pure", "half", "matched", "peptides"):
        values = np.column_stack([d[k] for d in by_sample])
        out[k] = values
        if k in ("original", "pure", "half"):
            out[k + "_bounded"] = np.clip(values, 0, 1)
    target = folder / f"{site}_{stage}.npz"
    save_npz(target, out)
    save_json(
        target.with_name(target.stem + "_series_agreement.json"),
        {"source_sha256": digest(target), "pairs": agreement(out)},
    )
    with np.errstate(invalid="ignore"):
        observed = np.isfinite(out["pure"])
        overlap = (out["matched"] > 0) & observed
    save_json(
        target.with_suffix(".json"),
        {
            "stage": stage,
            "site": site,
            "observed_gene_series": int(observed.sum()),
            "matched_gene_series": int(overlap.sum()),
            "matched_genes": int(overlap.any(1).sum()),
            "at_least_two_matched_backbones_gene_series": int(
                (out["matched"] >= 2).sum()
            ),
            "fraction_changed_under_bounded_pure_scale": float(
                np.mean(
                    np.abs(
                        out["pure_bounded"][observed]
                        - out["original_bounded"][observed]
                    )
                    > 1e-12
                )
            )
            if observed.any()
            else None,
            "mean_absolute_change_on_matched_gene_series": float(
                np.abs(
                    out["pure_bounded"][overlap] - out["original_bounded"][overlap]
                ).mean()
            )
            if overlap.any()
            else None,
            "source_sha256": source_sha,
            "pure_standards_sha256": digest(scale),
            "output_sha256": digest(target),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("study", type=Path)
    cli.add_argument("state", choices=["normal", "differentiate"])
    cli.add_argument("stage", choices=["early", "calibration", "held"])
    a = cli.parse_args()
    project(a.root, a.study, a.state, a.stage)
