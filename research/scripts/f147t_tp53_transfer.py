"""Reproduce the external isogenic fitness ranking and evaluate its transfer to one colon organoid."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
import pandas as pd

STUDY = "2026-12-05-f147t-tp53-transfer"
REFERENCE = "2026-12-05-f147t-colon"
WORKBOOK = "44320_2024_32_MOESM5_ESM.xlsx"
LINES = ["RKO", "RPE1", "A549"]


def source_contrast(intact, knockout):
    """High Bayes factor denotes depletion, reversing its direction as a fitness readout."""
    return np.asarray(intact) - np.asarray(knockout)


def rho(a, b):
    a, b = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def within_deciles(actual, prediction, reference):
    order = np.argsort(reference, kind="stable")
    groups = np.array_split(order, 10)
    return float(np.mean([rho(actual[i], prediction[i]) for i in groups]))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(root):
    folder = root / "analyses" / STUDY
    folder.mkdir(exist_ok=True, parents=True)
    source = root / "source-archives" / STUDY / WORKBOOK
    workbook = load_workbook(source, read_only=True, data_only=True)
    table = workbook["SuppTab4-ViabilityBF"].values
    header = list(next(table))
    rows = sorted(table, key=lambda x: x[0])
    genes = [r[0] for r in rows]
    if len(genes) != len(set(genes)):
        raise ValueError("Ambiguous external gene identities")
    scores = []
    means = []
    for line in LINES:
        intact, null, reported = (
            header.index(line + tag)
            for tag in ["-WTp53-BF", "-deltap53-BF", "-deltaBF(wt-deltap53)"]
        )
        wt = np.array([r[intact] for r in rows], dtype=float)
        ko = np.array([r[null] for r in rows], dtype=float)
        difference = source_contrast(wt, ko)
        if not np.allclose(difference, [r[reported] for r in rows], rtol=0, atol=1e-10):
            raise ValueError(
                "Reconstructed fitness direction differs from authored column"
            )
        scores.append(difference)
        means.append((wt + ko) / 2)
    assert np.isfinite(scores).all()
    # Freeze ranks on the full external axis. Target availability does not influence this blend.
    three_line = np.mean(
        pd.DataFrame(scores).rank(axis=1).to_numpy() / len(genes), axis=0
    )
    output = folder / "source_predictions.npz"
    np.savez_compressed(
        output,
        genes=genes,
        lines=LINES,
        contrasts=scores,
        means=means,
        equal_percentiles=three_line,
    )
    seal = {
        "source_workbook": WORKBOOK,
        "workbook_sha256": sha(source),
        "forecasts_sha256": sha(output),
        "gene_count": len(genes),
        "signed_source_contrasts_checked": len(genes) * len(LINES),
        "dataset": "EV4, SuppTab4-ViabilityBF",
        "source_doi": "10.1038/s44320-024-00032-x",
    }
    (folder / "source_seal.json").write_text(json.dumps(seal, indent=2) + "\n")


def score(root):
    folder = root / "analyses" / STUDY
    assay_folder = root / "analyses" / REFERENCE
    seal = json.loads((folder / "source_seal.json").read_text())
    assert sha(folder / "source_predictions.npz") == seal["forecasts_sha256"]
    source = np.load(folder / "source_predictions.npz")
    assay = np.load(assay_folder / "assay_depletion.npz")
    source_index = {g: i for i, g in enumerate(source["genes"])}
    assay_index = {
        g: i for i, g in enumerate(assay["genes"]) if assay["guide_counts"][i] >= 2
    }
    assert list(assay["states"]) == ["WT", "KO"] and list(assay["days"]) == [21, 36]
    observed = assay["replicate_scores"]
    output = {}
    for panel, bank_name in [("primary", "shared"), ("full", "all")]:
        bank = np.load(assay_folder / (bank_name + "_forecasts.npz"))
        forecast = bank["p"][list(bank["methods"]).index("anchored_433")]
        assert list(bank["ids"][:2]) == ["F147T_WT", "F147T_KO"]
        for direct in [True, False]:
            names = [
                g
                for g in bank["genes"]
                if g in source_index and g in assay_index and (direct or g != "TP53")
            ]
            assay_ix = [assay_index[g] for g in names]
            source_ix = [source_index[g] for g in names]
            bank_index = {g: i for i, g in enumerate(bank["genes"])}
            output_ix = [bank_index[g] for g in names]
            mean_rko = source["means"][0, source_ix]
            estimates = {
                s: source["contrasts"][i, source_ix] for i, s in enumerate(LINES)
            }
            estimates.update(
                equal_external_percentiles=source["equal_percentiles"][source_ix],
                rna_only=forecast[1, output_ix].astype(float)
                - forecast[0, output_ix].astype(float),
                static_zero=np.zeros(len(names)),
                generic_essentiality=mean_rko,
                generic_fitness=-mean_rko,
            )
            for day_ix, day in enumerate(assay["days"]):
                # Each of the four observed replicate scores is already a per-gene median over guides.
                replicate = (observed[1, day_ix] - observed[0, day_ix])[assay_ix]
                actual = replicate.mean(1)
                metrics = {
                    key: {
                        "spearman": rho(actual, pred),
                        "within_generic_essentiality_deciles": within_deciles(
                            actual, pred, mean_rko
                        ),
                        "individual_assay_replicates": [
                            rho(replicate[:, j], pred) for j in range(4)
                        ],
                    }
                    for key, pred in estimates.items()
                }
                output[f"{panel}_day{day}_" + ("complete" if direct else "no_tp53")] = {
                    "genes": len(names),
                    "tp53_included": "TP53" in names,
                    "assay_half_repeatability": rho(
                        replicate[:, ::2].mean(1), replicate[:, 1::2].mean(1)
                    ),
                    "methods": metrics,
                }
    receipt = dict(
        source_seal=seal,
        receiving_patients=1,
        receiving_colon_organoid="F147T",
        descriptive_source_cohort={
            "own_mean_essentiality_vs_contrast": {
                name: rho(source["contrasts"][i], source["means"][i])
                for i, name in enumerate(LINES)
            },
            "between_line_contrasts": {
                LINES[i]
                + "_vs_"
                + LINES[j]: rho(source["contrasts"][i], source["contrasts"][j])
                for i in range(len(LINES))
                for j in range(i + 1, len(LINES))
            },
        },
        scoring=output,
    )
    (folder / "scores.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    {"freeze": freeze, "score": score}[args.action](args.root)
