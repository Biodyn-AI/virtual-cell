"""Study 709. Score frozen estradiol RNA changes without importing any assay or predictor."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from vhcell.systems_field import build_field, losses, _summaries


PLAN = "f6b024c2f2fc8727460b960dc0d8b59484fd771476dc37fd079dc8356ca234cd"
FOCAL = {"integrated": None, "704.recruitment": "exogenous", "696.joint": "original"}
RESERVED = {"field", "singles", "pairs", "own_pairs"}
SEED = 689


def _check(predictions, target, chromosomes, labels, label_groups):
    if (target.ndim != 2 or target.shape[1] not in (3, 4)
            or predictions.shape != (len(labels), *target.shape)
            or chromosomes.shape != (len(target),) or chromosomes.dtype.kind != "U"
            or len(np.unique(chromosomes)) < 2 or not np.isfinite(target).all()
            or not np.isfinite(predictions).all()):
        raise ValueError("Incomplete panel, rotations or chromosomes")
    if (not all(isinstance(s, str) and s and not s.startswith("group:") for s in labels)
            or len(set(labels)) != len(labels) or not set(FOCAL) <= set(labels)
            or set(labels) & RESERVED):
        raise ValueError("Missing or ambiguous label")
    if not {"original", "exogenous"} <= label_groups.keys():
        raise ValueError("Missing comparison sets")
    for key, members in label_groups.items():
        if (not isinstance(key, str) or not key or isinstance(members, str) or not len(members)
                or len(set(members)) != len(members) or not set(members) <= set(labels)):
            raise ValueError("Unknown or duplicate group member")
    for model, tag in FOCAL.items():
        if tag and set(label_groups[tag]) & set(FOCAL) != {model}:
            raise ValueError("Changed information budgets")


def _groups(labels, spec, label_groups):
    """Sets of pair indices. All output indices use the original expanded field order."""
    left, right = np.array([s[:2] for s in spec]).T
    masks = {key: np.isin(labels, list(members)) for key, members in label_groups.items()}
    keys = {}
    for model, tag in FOCAL.items():
        idx = labels.index(model)
        eligible = masks[tag] if tag else np.ones(len(labels), dtype=bool)
        inside = eligible[left] & eligible[right]
        contains = (left == idx) | (right == idx)
        rivals = inside & ~contains
        same = left == right
        parts = dict(field=rivals, singles=rivals & same, pairs=rivals & ~same,
                     own_pairs=inside & contains & ~same)
        if not parts["field"].any():
            raise ValueError("No eligible competitors")
        for family, members in masks.items():
            if family != tag:
                parts["group:" + family] = rivals & members[left] & members[right]
        keys[model] = {k: np.flatnonzero(part).tolist() for k, part in parts.items() if part.any()}
    return keys


def _panel(predictions, target, chrom, order, spec):
    """Keep the per-gene weighting after averaging absolute errors over rotations."""
    sums = np.zeros((len(order), len(spec)))
    split_points = []
    for i in range(target.shape[1]):
        block, counts = losses(target[:, i:i+1], predictions[:, :, i:i+1], chrom, order, spec)
        sums += block
        split_points.append(block.sum(axis=0)/len(target))
    sums /= target.shape[1]
    points = sums.sum(axis=0)/counts.sum()
    omitted = np.empty_like(sums)
    # Compute omissions directly to avoid subtracting nearly equal losses.
    for i in range(len(order)):
        omitted[i] = sums[np.arange(len(order)) != i].sum(axis=0)/(counts.sum()-counts[i])
    np.testing.assert_allclose(np.mean(split_points, axis=0), points, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(points[:len(predictions)], np.abs(predictions-target).mean(axis=(1, 2)),
                               rtol=2e-13, atol=2e-13)
    return dict(chromosomes=np.array(order), sums=sums, counts=counts, points=points,
                split_points=np.array(split_points), omissions=omitted)


def _selection(groups, points, omissions):
    models, tags, winners, leave_out = [], [], [], []
    for model, families in groups.items():
        for tag, idx in families.items():
            models.append(model)
            tags.append(tag)
            winners.append(idx[points[idx].argmin()])
            leave_out.append(np.asarray(idx)[omissions[:, idx].argmin(axis=1)])
    return dict(group_model=np.array(models), group_name=np.array(tags),
                winner_indices=np.asarray(winners), omission_indices=np.stack(leave_out, axis=1))


def _weights(width, draws):
    choice = np.random.default_rng(SEED).integers(width, size=(draws, width))
    weights = np.zeros((draws, width))
    np.add.at(weights, (np.arange(draws)[:, None], choice), 1.)
    return weights


def _records(panel, names, n_labels, groups, draws, chunk=64):
    """Stream fixed comparisons once per block. Track independent minima for every draw."""
    width = len(panel["counts"])
    weights = _weights(width, draws)
    denom = weights @ panel["counts"]

    def matrix(idx):
        # Reuse point and omission arithmetic exactly, including recorded tie order.
        rows = np.vstack((panel["points"][idx], panel["omissions"][:, idx],
                          (weights @ panel["sums"][:, idx])/denom[:, None]))
        return np.asfortranarray(rows)

    columns = [names.index(model) for model in FOCAL]
    chosen = matrix(columns).T
    models, tags = panel["group_model"], panel["group_name"]
    membership = np.zeros((len(names), len(tags)), bool)
    fixed = np.zeros((len(names), len(columns)), bool)
    for k, (model, tag) in enumerate(zip(models, tags, strict=True)):
        membership[groups[model][tag], k] = True
    for j, model in enumerate(FOCAL):
        members = groups[model]
        fixed[:n_labels, j] = True
        fixed[columns[j], j] = False
        fixed[members["field"] + members["own_pairs"], j] = True
    minima = np.full((len(denom)+width+1, len(tags)), np.inf, order="F")
    for start in range(0, len(names), chunk):
        idx = np.arange(start, min(start+chunk, len(names)))
        values = matrix(idx)
        for k, mask in enumerate(membership[idx].T):
            if mask.any():
                local = values if mask.all() else values[:, mask]
                np.minimum(minima[:, k], local.min(axis=1), out=minima[:, k])
        for j, model in enumerate(FOCAL):
            mask = fixed[idx, j]
            if not mask.any():
                continue
            labels = [names[k] for k in idx[mask]]
            block = values if mask.all() else values[:, mask]
            yield from _summaries(labels, chosen[j], block, labels, [1]*len(labels), width, draws, model)
    for j, model in enumerate(FOCAL):
        loc = np.flatnonzero(models == model)
        labels = tags[loc].tolist()
        winners = [names[k] for k in panel["winner_indices"][loc]]
        counts = [len(groups[model][key]) for key in labels]
        np.testing.assert_equal(minima[0, loc], panel["points"][panel["winner_indices"][loc]])
        expected = np.take_along_axis(panel["omissions"], panel["omission_indices"][:, loc], axis=1)
        np.testing.assert_equal(minima[1:width+1, loc], expected)
        yield from _summaries(labels, chosen[j], minima[:, loc], winners, counts, width, draws, model)


def _write(path, record):
    with path.open("x") as f:
        json.dump(record, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def score(output, predictions, target, chromosomes, names, label_groups):
    """One complete, already enrolled setting. Only masked and frozen arrays belong here."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    p = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    chrom = np.asarray(chromosomes)
    labels = list(names)
    _check(p, y, chrom, labels, label_groups)
    full_names, spec = build_field(labels)
    groups = _groups(labels, spec, label_groups)
    order = np.unique(chrom).tolist()
    panel = _panel(p, y, chrom, order, spec)
    panel.update(_selection(groups, panel["points"], panel["omissions"]))
    trigger = [m for m in ("integrated", "704.recruitment")
               if panel["points"][labels.index(m)] < panel["points"][groups[m]["field"]].min()]
    schedules = [16384, 65536] if trigger else [16384]
    output.mkdir()
    with (output/"losses.npz").open("xb") as f:
        np.savez_compressed(f, **panel)
    _write(output/"field.json", dict(labels=labels, spec=spec, names=full_names, groups=groups,
           label_groups={k: [s for s in labels if s in v] for k, v in label_groups.items()}))
    selected = []
    rows = 0
    with (output/"comparisons.jsonl.gz").open("xb") as raw, \
         gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=2, mtime=0) as stream:
        for draws in schedules:
            for record in _records(panel, full_names, len(labels), groups, draws):
                stream.write((json.dumps(record, separators=(",", ":"), allow_nan=False)+"\n").encode())
                rows += 1
                if record["comparison"] in groups[record["model"]]:
                    selected.append(record)
    files = {}
    for key in ("field.json", "losses.npz", "comparisons.jsonl.gz"):
        with (output/key).open("rb") as f:
            files[key] = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(plan=PLAN, files=files, seed=SEED, schedules=schedules, trigger=trigger,
                  genes=len(target), rotations=y.shape[1], chromosomes=order,
                  labels=len(labels), expanded=len(full_names), rows=rows, selected=selected)
    _write(output/"summary.json", report)
    return report
