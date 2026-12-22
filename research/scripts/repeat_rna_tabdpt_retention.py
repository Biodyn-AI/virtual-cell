"""Forecast a third equally spaced human RNA chase sample from the first two samples."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .repeat_rna_sequence_retention import ENSEMBL_GENE, sequence_features
from .repeat_rna_two_clock_transfer import clock_features, forecast_panel

MANIFEST = Path(__file__).resolve().parents[1] / "models/rna_two_clock_retention/saluki_tabdpt.json"
FEATURES = (
    "initial",
    "recent",
    "log_ratio",
    "log_ratio_variance",
    "reliability",
    "shrunk_log_ratio",
    "initial_depth",
    "recent_depth",
    "initial_spread",
    "recent_spread",
    "median_initial",
    "median_recent",
)


def stable_ids(genes):
    """Match published gene estimates across Ensembl versions without merging input rows."""
    values = np.asarray(genes)
    if values.ndim != 1 or (values.size and values.dtype.kind not in "US"):
        raise ValueError("Expected a one-dimensional string array of Ensembl human gene IDs")
    identifiers = []
    for value in values.astype(str):
        match = ENSEMBL_GENE.fullmatch(value)
        if not match:
            raise ValueError(f"Expected an Ensembl human gene ID, got {value!r}")
        identifiers.append(match[1])
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Gene IDs must be unique after removing Ensembl version suffixes")
    return np.asarray(identifiers, dtype="U15")


def verified_assets(folder):
    """Check donor panels, prior, upstream source and checkpoint before loading the estimator."""
    model = json.loads(MANIFEST.read_text())
    for name, expected in model["files"].items():
        with (folder / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Different model asset: {name}")
    return model


def original_tabdpt(x, residual, query, checkpoint, device):
    import torch

    # Load the checked release even if another TabDPT version is installed.
    sys.path.insert(0, str(checkpoint.parent.resolve()))
    try:
        import tabdpt
    finally:
        sys.path.pop(0)
    if Path(tabdpt.__file__).resolve().parent != (checkpoint.parent / "tabdpt").resolve():
        raise ValueError(
            "Restart with the packaged TabDPT source before importing any other version"
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    torch.set_num_threads(2)
    regressor = tabdpt.TabDPTRegressor(
        model_weight_path=str(checkpoint),
        device=device,
        use_flash=False,
        compile=False,
        verbose=False,
    )
    # fit() supplies historical examples for in-context inference. The neural weights stay frozen.
    regressor.fit(x, residual)
    distribution = regressor.predict(
        query,
        n_ensembles=8,
        context_size=len(residual),
        batch_size=256,
        seed=42,
        output_type="full",
    )
    return {
        "mean": tabdpt.distribution_mean(distribution),
        "median": tabdpt.distribution_median(distribution),
    }


def predict(
    genes,
    chrom,
    counts,
    hours,
    scores,
    model,
    assets,
    *,
    query_genes=None,
    device="cpu",
    engine=original_tabdpt,
):
    """Use all eligible early genes for population shrinkage before selecting optional queries."""
    if not np.isfinite(hours) or hours <= 0:
        raise ValueError("The sampling interval in hours must be positive and finite")
    genes, chrom, counts = map(np.asarray, (genes, chrom, counts))
    stable = stable_ids(genes)
    exponents = {k: spec["exponent"] for k, spec in model["folds"].items()}
    eligible, physical_all = forecast_panel(stable, chrom, counts, exponents)
    eligible_mask = np.isin(stable, eligible)
    if query_genes is None:
        selected = np.ones(len(eligible), dtype=bool)
    else:
        requested = stable_ids(query_genes)
        missing = np.setdiff1d(requested, eligible)
        if len(missing):
            raise ValueError(
                f"{len(missing)} requested genes are absent or ineligible, including {missing[0]}"
            )
        selected = np.isin(eligible, requested)
    selected_ids = eligible[selected]
    physical = physical_all[selected]
    fold_id = chrom[eligible_mask][selected] % 2
    means = np.empty(len(selected_ids))
    medians = np.empty(len(selected_ids))
    available = np.zeros(len(selected_ids), dtype=bool)
    if len(selected_ids):
        features = clock_features(counts[eligible_mask])
        query = np.column_stack(
            [*(features[name][selected] for name in FEATURES), np.full(len(selected_ids), hours)]
        )
        for fold in (0, 1):
            rows = fold_id == fold
            if not rows.any():
                continue
            median = model["folds"][str(fold)]["training_sequence_median"]
            prior, known, interaction = sequence_features(
                selected_ids[rows], query[rows, 1], scores, median
            )
            augmented = np.column_stack((query[rows], prior, known, interaction))
            with np.load(assets / f"donors_{fold}.npz", allow_pickle=False) as donor:
                correction = engine(
                    donor["x"],
                    donor["residual"],
                    augmented,
                    assets / "tabdpt1_3.safetensors",
                    device,
                )
            for summary, values in (("mean", means), ("median", medians)):
                residuals = np.asarray(correction[summary])
                if residuals.shape != (rows.sum(),) or not np.isfinite(residuals).all():
                    raise ValueError("Invalid TabDPT residual output")
                values[rows] = np.clip(physical[rows] + residuals, 0, 1)
            available[rows] = known.astype(bool)
    return dict(
        genes=genes[eligible_mask][selected],
        physical=physical,
        chromosome_fold=fold_id,
        sequence_available=available,
        predicted_mean=means,
        predicted_median=medians,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path, help="NPZ with genes, chrom, early and hours")
    parser.add_argument("output", type=Path, help="Write the forecast to a new NPZ")
    parser.add_argument(
        "--assets",
        required=True,
        type=Path,
        help="Verified folder containing donors, sequence prior, TabDPT and weights",
    )
    parser.add_argument("--hours", type=float, help="Override the NPZ sampling interval")
    parser.add_argument(
        "--genes",
        type=Path,
        help="Optional subset, one Ensembl ID per line, after computing sample statistics",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    model = verified_assets(args.assets)
    queries = args.genes.read_text().splitlines() if args.genes else None
    with (
        np.load(args.earlier, allow_pickle=False) as earlier,
        np.load(args.assets / "sequence.npz", allow_pickle=False) as sequence,
    ):
        hours = args.hours if args.hours is not None else float(earlier["hours"].item())
        scores = dict(zip(sequence["genes"], sequence["mean"], strict=True))
        output = predict(
            earlier["genes"],
            earlier["chrom"],
            earlier["early"],
            hours,
            scores,
            model,
            args.assets,
            query_genes=queries,
            device=args.device,
        )
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **output)


if __name__ == "__main__":
    main()
