"""Preserve frozen H1 perturbation means while varying individual simulated cells."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from competitive_arc_reference import digest, read_splits
from competitive_arc_reference_kolf import add_donors
from competitive_arc_reference_predict import predict
from competitive_crispri import dump, load
from competitive_luan_de import OriginalCounts, constant_mwu, fold, real_mwu, repeated_mean


LAWS = ("tiled", "empirical", "root")
MEANS = ("centered", "liu")


def render_target(controls, target_mean, law):
    """Match log-space means. The shared sampled cell order preserves joint detections."""
    if law not in LAWS[1:]:
        raise ValueError("Expected empirical or root cell variation")
    values = controls if law == "empirical" else np.sqrt(controls)
    sampled_mean = values.mean(axis=1, dtype=np.float64)
    gain = np.divide(target_mean, sampled_mean, out=np.zeros_like(sampled_mean), where=sampled_mean > 0)
    cells = (values * gain[:, None]).astype(np.float32)
    missing = (sampled_mean == 0) & (target_mean > 0)
    cells[missing] = target_mean[missing, None]
    return cells, int(missing.sum())


def sample_cells(targets, counts, pool, split):
    selected = []
    for name, n in zip(targets, counts, strict=True):
        seed = sha256(f"population-v1/{split}/{name}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(seed[:8], "little"))
        selected.append(rng.choice(pool, size=n, replace=False))
    return selected


def prepare(raw, subsets, fitted, quantitative, output, seal):
    axis = load(raw / "axis.json.gz")
    splits = read_splits(raw)
    sources = add_donors(raw, subsets, axis["targets"], axis["genes"])
    with np.load(fitted) as model, np.load(quantitative) as nominal:
        genes = model["genes"]; control = model["control"]
        if genes.tolist() != axis["genes"] or not np.array_equal(genes, nominal["genes"]):
            raise ValueError("Frozen models use different genes")
        bank = dict(genes=genes, control=control)
        for split in ("validation", "test"):
            targets = sorted(splits[split.title()])
            if targets != nominal[split + "_targets"].tolist():
                raise ValueError("Mismatched perturbation identities")
            rows = [axis["targets"].index(t) for t in targets]
            with (raw / f"pert_counts_{split.title()}.csv").open() as table:
                counts = {row["target_gene"]: int(row["n_cells"]) for row in csv.DictReader(table)}
            portable = predict(model, {k: v[rows] for k, v in sources.items()}, targets)
            bank.update({split + "_targets": np.array(targets), split + "_counts": np.array([counts[t] for t in targets]),
                         split + "_centered": portable["nonnegative_mean"], split + "_centered_delta": portable["delta"],
                         split + "_liu": np.maximum(0., nominal[split + "_liu"] + control)})
    np.savez_compressed(output, **bank)
    dump(seal, dict(sha256=digest(output), seed="population-v1/{split}/{target}",
                    fitted_sha256=digest(fitted), quantitative_sha256=digest(quantitative)))


def simulate(bank_path, seal_path, split, ranges, output, selection):
    seal = load(seal_path)
    if digest(bank_path) != seal["sha256"]:
        raise ValueError("Frozen mean bank changed")
    fixed_methods = seal.get("fixed_methods")
    names = sorted({key.split("_")[0] for key in fixed_methods}) if fixed_methods else MEANS
    with np.load(bank_path) as bank:
        targets = bank[split + "_targets"].tolist(); genes = bank["genes"].tolist()
        counts = bank[split + "_counts"]
        # Cell-Eval represents individual expression measurements as float32, even for a tiled bank.
        means = {m: bank[split + "_" + m].astype(np.float32) for m in names}
    methods = fixed_methods or [m + "_" + law for m in MEANS for law in LAWS]
    if split == "test" and not fixed_methods:
        chosen = load(selection)
        if chosen["sha256"] != seal["sha256"]:
            raise ValueError("A different forecast bank was used for selection")
        methods = sorted(set([chosen["winner"], chosen["variable"], chosen["variable"].split("_")[0] + "_tiled"]))
    print("Reading original training controls", flush=True)
    controls = OriginalCounts(ranges, "train", [], genes)
    n_controls = len(controls.labels)
    if n_controls != 38176:
        raise ValueError("Expected 38,176 original training controls")
    indices = sample_cells(targets, counts, n_controls, split)
    bounds = n_controls + np.r_[0, counts.cumsum()]
    labels = np.repeat(np.arange(len(targets) + 1), np.r_[n_controls, counts]).astype(np.int32)
    shape = (len(targets), len(genes))
    prob = {m: np.empty(shape, np.float64) for m in methods}
    folds = {m: np.empty(shape, np.float32) for m in methods}
    errors = dict.fromkeys(methods, 0.); absent = dict.fromkeys(methods, 0)
    for start in range(0, len(genes), 64):
        end = min(start + 64, len(genes)); cols = slice(start, end)
        ref = controls.normalized(start, end, 53912.)
        ctrl_mean = ref.mean(axis=1)
        samples = [np.ascontiguousarray(ref[:, ids]) for ids in indices]
        for method in methods:
            name, law = method.split("_")
            desired = means[name][:, cols]
            if law == "tiled":
                prob[method][:, cols] = constant_mwu(ref, desired, counts)
                realized = repeated_mean(desired, counts)
            else:
                combined = np.empty((end - start, len(labels)), np.float32)
                combined[:, :n_controls] = ref
                realized = np.empty_like(desired)
                for i, sample in enumerate(samples):
                    cells, fallback = render_target(sample, desired[i], law)
                    combined[:, bounds[i]:bounds[i + 1]] = cells
                    absent[method] += fallback
                    realized[i] = cells.mean(axis=1, dtype=np.float32)
                    errors[method] = max(errors[method], float(np.max(abs(cells.mean(axis=1, dtype=np.float64) - desired[i]))))
                prob[method][:, cols] = real_mwu(combined, labels)
            folds[method][:, cols] = fold(realized, ctrl_mean)
        if start % 2048 == 0:
            print(f"{split} {end}/{len(genes)} genes", flush=True)
    if max(errors.values()) > 1e-5:
        raise ValueError(f"Population means drifted {errors}")
    arrays = dict(genes=np.array(genes), targets=np.array(targets), methods=np.array(methods), counts=counts,
                  mean_errors=np.array([errors[m] for m in methods]), fallbacks=np.array([absent[m] for m in methods]),
                  sha256=np.array(seal["sha256"]))
    for m in methods:
        arrays["p_" + m] = prob[m]; arrays["fc_" + m] = folds[m]
    np.savez_compressed(output, **arrays)
    print("Completed", split, errors, absent, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="stage", required=True)
    p = commands.add_parser("prepare")
    for key in ("raw", "subsets", "fitted", "quantitative", "output", "seal"):
        p.add_argument(key, type=Path)
    p = commands.add_parser("simulate")
    for key in ("bank_path", "seal_path", "split", "ranges", "output"):
        p.add_argument(key, type=str if key == "split" else Path)
    p.add_argument("--selection", type=Path)
    args = vars(cli.parse_args())
    {"prepare": prepare, "simulate": simulate}[args.pop("stage")](**args)
