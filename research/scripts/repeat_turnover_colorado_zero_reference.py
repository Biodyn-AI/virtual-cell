"""Audit shared zero-hour isotope envelopes in the physically matched Colorado series."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_colorado_measure import published_sites
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_data import permitted_genes
from repeat_turnover_sparse_source import save_json, save_npz
from scipy.stats import spearmanr


def observed_old(timed, zero, sites):
    if np.any(np.asarray(zero) <= 0) or np.any(np.asarray(sites) <= 0):
        raise ValueError("Invalid physical envelope or exchange-site count")
    return 1 - (np.asarray(timed) / zero - 1) / (0.94 ** np.asarray(sites) - 1)


def correlations(quant):
    q6 = quant[["e1", "e2"]].to_numpy()
    q24 = quant[["l1", "l2"]].to_numpy()
    r = [
        [float(spearmanr(q6[:, i], q24[:, j]).statistic) for j in range(2)]
        for i in range(2)
    ]
    return {
        "n": len(quant),
        "early_late_rho": r,
        "mean_rho_own_minus_cross": float((r[0][0] + r[1][1] - r[0][1] - r[1][0]) / 2),
        "late_duplicate_mae": float(np.mean(abs(q24[:, 0] - q24[:, 1]))),
        "late_duplicate_rho": float(spearmanr(q24[:, 0], q24[:, 1]).statistic),
    }


def analyze(root, site, stage):
    allowed = permitted_genes(root, site, stage)
    native = root.parent / "2026-12-07-repeat-turnover-colorado"
    state = "normal" if site == "colorado" else "differentiate"
    paths = {}
    four = {}
    for endpoint, h, tag in (("early", 6, "e"), (stage, 24, "l")):
        for j in (1, 2):
            file = native / endpoint / state / f"paired_{h}h_series{j}.npz"
            with np.load(file) as s:
                if endpoint == stage and not set(s["gene"].tolist()) <= allowed:
                    raise ValueError("Late Colorado peptide outside permitted group")
                f = pd.DataFrame(
                    {
                        k: s[k]
                        for k in (
                            "gene",
                            "sequence",
                            "charge",
                            "old",
                            "baseline_m0",
                            "timed_m0",
                        )
                    }
                )
            f = f[f.gene.isin(allowed)].set_index(["gene", "sequence", "charge"])
            if f.index.has_duplicates:
                raise ValueError("Duplicated precursor in physical sample")
            four[tag + str(j)] = f
            paths[str(file.relative_to(native))] = digest(file)
    shared = four["e1"].index
    for v in four.values():
        shared = shared.intersection(v.index)
    common = {k: v.loc[shared] for k, v in four.items()}
    site_file = native / "source/S1_hiPSC_sites.xlsx"
    scale = published_sites(site_file)
    n = np.array(
        [sum(scale[aa] for aa in s) for s in shared.get_level_values("sequence")]
    )
    zero = {j: common["e" + str(j)].baseline_m0.to_numpy() for j in (1, 2)}
    for j in (1, 2):
        if not np.array_equal(zero[j], common["l" + str(j)].baseline_m0):
            raise ValueError(
                "Early and late samples unexpectedly have different physical baseline measurements"
            )
    physical = {}
    values = {}
    for name in ("registered", "swap_late_reference", "mean_both_references"):
        columns = {}
        for tag in ("e", "l"):
            for j in (1, 2):
                k = tag + str(j)
                source = common[k]
                baseline = (
                    (zero[1] + zero[2]) / 2
                    if name == "mean_both_references"
                    else zero[3 - j]
                    if tag == "l" and name == "swap_late_reference"
                    else zero[j]
                )
                q = observed_old(source.timed_m0.to_numpy(), baseline, n)
                if name == "registered" and not np.allclose(
                    q, source.old, rtol=0, atol=1e-12
                ):
                    raise ValueError(
                        "Reconstructed fractions differ from original chemistry"
                    )
                columns[k] = q
        quant = pd.DataFrame(columns, index=shared)
        gene = (
            quant.groupby(level=["gene", "sequence"])
            .median()
            .groupby(level="gene")
            .median()
            .clip(0, 1)
        )
        physical[name] = {
            "precursor_unbounded": correlations(quant),
            "gene_bounded": correlations(gene),
        }
        values[name] = gene[["l1", "l2"]].to_numpy()
    delta = abs(values["registered"] - values["swap_late_reference"]).mean(axis=1)
    rng = np.random.default_rng(2740)
    means = np.array(
        [np.mean(rng.choice(delta, len(delta), replace=True)) for _ in range(5000)]
    )
    out = {
        "condition": site,
        "role": stage,
        "complete_matched_precursors": len(shared),
        "complete_genes": len(delta),
        "physical_baseline_m0_mean_absolute_difference": float(
            np.mean(abs(zero[1] - zero[2]))
        ),
        "gene_retention_mean_absolute_change_under_swap": float(delta.mean()),
        "gene_bootstrap_ci95_for_mean_absolute_change": np.quantile(
            means, [0.025, 0.975]
        ).tolist(),
        "correlations": physical,
        "native_source_sha256": paths,
        "exchange_table_sha256": digest(site_file),
    }
    folder = root / "sensitivity/zero_reference"
    stored = folder / (site + "_" + stage + "_target.npz")
    save_npz(
        stored,
        {
            "ids": gene.index.to_numpy(str),
            "physical": np.array(["series1", "series2"]),
            **values,
        },
    )
    save_json(root / "sensitivity/zero_reference" / (site + "_" + stage + ".json"), out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=("colorado", "colorado_diff"))
    cli.add_argument("stage", choices=("calibration", "held"))
    a = cli.parse_args()
    (a.root / "sensitivity/zero_reference").mkdir(exist_ok=True, parents=True)
    analyze(a.root, a.site, a.stage)
