"""Recover known physical iPSC mixtures from directly measured monoisotopic shares."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_colorado_measure import published_sites
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def responses(zero, full, expected):
    pure = 1 - full / zero
    # A missing or nondirectional physical contrast cannot calibrate a peptide.
    measured = np.where((pure >= 0.02) & (pure <= 0.98), pure, expected)
    return {
        "sequence": expected,
        "pure_standard": measured,
        "half_blend": (expected + measured) / 2,
    }


def standard_payload(sequences, charges, zero, full, expected):
    scales = responses(zero, full, expected)
    return {
        "sequence": np.asarray(sequences, dtype=str),
        "charge": charges,
        "zero_m0": zero,
        "full_m0": full,
        "expected": scales["sequence"],
        "pure_standard": scales["pure_standard"],
        "half_blend": scales["half_blend"],
    }


def estimates(observed, zero, amplitudes):
    signal = 1 - observed / zero
    return {k: 1 - signal / response for k, response in amplitudes.items()} | {
        "constant": np.full(len(zero), 0.5)
    }


def run(root, line="ipsc"):
    folder = root / "source/known_fractions"
    archived = folder / f"{line}_benchmark_results_v1.0.0_m0_ma_recovery.csv"
    # The author table also includes fitted, all-mixture estimates. Select only
    # the physical measurements and identifiers during the actual file read.
    cols = pd.read_csv(archived, usecols=["sequence", "charge", "m0_obs", "proportion"])
    if cols.duplicated(["sequence", "charge", "proportion"]).any():
        raise ValueError("Duplicated physical standard observation")
    panel = cols.pivot(
        index=["sequence", "charge"], columns="proportion", values="m0_obs"
    ).sort_index()
    nominal_proportions = (np.arange(9) * 12.5).tolist()
    expected_design = [p for p in nominal_proportions if line != "cm" or p != 50]
    if panel.columns.tolist() != expected_design:
        raise ValueError("Unexpected or incomplete known-proportion standard series")
    sites = published_sites(
        root / "source/S1_hiPSC_sites.xlsx",
        {"ipsc": "iPSC", "ac16": "AC16", "cm": "iPSC-CM"}[line],
    )
    sequence = np.array(panel.index.get_level_values("sequence"))
    # The released search marks oxidized methionine explicitly. Preserve each
    # peptidoform as a distinct isotope standard; use its amino acids for the
    # paper site law. Unmodified time-course precursors never match a modified key.
    backbone = [s.replace("M[15.99]", "M") for s in sequence]
    expected = 1 - np.power(0.94, [sum(sites[c] for c in seq) for seq in backbone])
    zero, full = panel[0.0].to_numpy(), panel[100.0].to_numpy()
    valid = np.isfinite(zero) & (zero > 0) & (expected > 0)
    zero, full, expected = zero[valid], full[valid], expected[valid]
    panel = panel.iloc[np.flatnonzero(valid)]
    amplitudes = responses(zero, full, expected)
    results_dir = root / "known_mixture"
    if line != "ipsc":
        results_dir = results_dir / line
    results_dir.mkdir(parents=True, exist_ok=True)
    calibrators = results_dir / "calibrators_by_precursor.npz"
    save_npz(
        calibrators,
        standard_payload(
            sequence[valid],
            np.asarray(panel.index.get_level_values("charge")),
            zero,
            full,
            expected,
        ),
    )
    records = []
    for pct in panel.columns[1:-1]:
        measured = panel[pct].to_numpy()
        keep = np.isfinite(measured)
        values = estimates(
            measured[keep], zero[keep], {k: v[keep] for k, v in amplitudes.items()}
        )
        for method, raw in values.items():
            for constrained in (True, False):
                residual = (np.clip(raw, 0, 1) if constrained else raw) - (
                    1 - pct / 100
                )
                records.append(
                    {
                        "percent_labeled": float(pct),
                        "method": method,
                        "range_constrained": constrained,
                        "n": len(raw),
                        "mae": float(np.abs(residual).mean()),
                        "median_ae": float(np.median(np.abs(residual))),
                        "bias": float(residual.mean()),
                    }
                )
    frame = pd.DataFrame(records)
    mean_scores = {
        ("clipped" if limited else "raw"): {
            m: float(df.mae.mean()) for m, df in group.groupby("method")
        }
        for limited, group in frame.groupby("range_constrained")
    }
    nominal = 1 - full / zero
    summary = {
        "eligible_precursors": int(valid.sum()),
        "archive_precursors": len(valid),
        "modified_precursors_retained_separately": sum(
            s != b for s, b in zip(sequence, backbone)
        ),
        "empiric_fallback": int((~((nominal >= 0.02) & (nominal <= 0.98))).sum()),
        "held_mixtures": len(panel.columns) - 2,
        "mean_absolute_error": mean_scores,
        "per_mixture": records,
        "author_measurements_sha256": digest(archived),
        "scale_sha256": digest(root / "source/S1_hiPSC_sites.xlsx"),
        "pure_calibrators_sha256": digest(calibrators),
        "source_commit": "5139115470cba160e69e7cfd7165148305774f9a",
    }
    if line != "ipsc":
        summary["nominal_intermediate_mixtures"] = 7
        summary["missing_planned_proportions"] = sorted(
            set(nominal_proportions) - set(panel.columns)
        )
    save_json(results_dir / "scores_with_identified_calibrators.json", summary)
    print(mean_scores, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--line", choices=["ipsc", "ac16", "cm"], default="ipsc")
    args = cli.parse_args()
    run(args.root, args.line)
