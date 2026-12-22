"""Freeze the released recipient-only Liu model and a validation-tuned version without donor profiles."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from competitive_arc_reference import SOURCE, upstream
from competitive_crispri import dump, load
from competitive_expanded import partition
from competitive_specificity import paired_excess


def check_targets(train, validation_targets, hold, genes):
    all_targets = train + validation_targets + hold
    if len(set(all_targets)) != len(all_targets):
        raise ValueError("Registered train/validation/hold overlap or duplicates")
    if set(all_targets) - set(genes):
        raise ValueError("Intervention is missing from the published model's gene axis")


def validation(truth, pred, mean, columns):
    actual = truth[:, columns] - mean[columns]
    estimate = pred[:, columns] - mean[columns]
    score = float(paired_excess(actual, estimate).mean())
    gain = min((.1, .25, .5, 1.), key=lambda g: np.abs(actual - g * estimate).mean())
    return score, gain


def freeze(feng_scratch, root, liu_dir, out, receipt):
    registry_path = root / "competitive_expanded_split.json"
    model_path = root / "competitive_pathway_frozen.json.gz"
    registry, model = load(registry_path), load(model_path)
    genes, test = registry["genes"], model["targets"]
    train_file, val_file = feng_scratch / "development.npz", feng_scratch / "validation.npz"
    train, y = partition(train_file, registry, registry["splits"]["development"])
    val, z = partition(val_file, registry, registry["splits"]["validation"])
    check_targets(train, val, test, genes)
    columns = np.asarray(model["output_genes"], dtype=int)
    valid = np.isfinite(y).all(axis=0) & np.isfinite(z).all(axis=0)
    valid &= ~np.isin(genes, registry["targets"] + test)
    if not np.array_equal(np.flatnonzero(valid), columns):
        raise ValueError("Published and native output masks disagree")
    # The authors' entry point and default values run unchanged. The tuned reference
    # also gets the same validation-selected amplitude grid as the project's model.
    original = upstream(liu_dir, "linear")
    observed = pd.DataFrame(y.astype(np.float32), index=train, columns=genes)
    mean = np.nan_to_num(np.nanmean(y, axis=0))
    queries = val + test
    best = None
    record, forecasts = {}, {}
    for dim in (5, 10, 25, 50):
        for penalty in (.1, 1., 10., 100.):
            prediction = original.linear_from_training(observed, train, queries, k=dim, alpha=penalty)
            pred = prediction.loc[queries, genes].to_numpy(dtype=float)
            if not np.isfinite(pred).all():
                raise ValueError("Published model abstained within the registered gene panel")
            score, gain = validation(z, pred[:len(val)], mean, columns)
            row = dict(components=dim, alpha=penalty, gain=gain, advantage=score)
            record[f"{dim}_{penalty}"] = row
            if dim == original.K_PERT and penalty == original.RIDGE_ALPHA:
                forecasts["liu_training"] = pred[len(val):].astype(np.float32)
            if best is None or score > best["advantage"]:
                best = row
                forecasts["tuned"] = (mean + gain * (pred[len(val):] - mean)).astype(np.float32)
    np.savez_compressed(out, targets=np.asarray(test), genes=np.asarray(genes), **forecasts)
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in (registry_path, model_path, train_file, val_file)}
    dump(receipt, dict(bank_sha256=sha256(out.read_bytes()).hexdigest(), input_hashes=hashes, best=best,
                       released=record["10_0.1"], ledger=record, validation_targets=len(val),
                       training_targets=len(train), reserved_targets=len(test), downstream_outputs=len(columns),
                       public_source_sha256=SOURCE["linear"], released_amplitude=1))
    print("Sealed recipient-only reference", best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("feng_scratch", "results_dir", "published_source_dir", "output", "receipt"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    freeze(args.feng_scratch, args.results_dir, args.published_source_dir, args.output, args.receipt)
