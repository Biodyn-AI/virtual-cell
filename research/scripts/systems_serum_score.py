"""Study 756. Compare posterior serum estimates on one complete, locked panel."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import systems_polysomes_context_score as base
from vhcell.systems_field import build_field, _summaries


PLAN = "70f2672df188d78ebec3fbfcfe67033bc768fb7d9c5c318ef2d10dffd7996ae8"
MODEL = "posterior"
REQUIRED = {MODEL, "688.zero", "integrated"}


def _groups(labels, families, spec):
    if (not all(isinstance(s, str) and s and not s.startswith("group:") for s in labels)
            or not REQUIRED <= set(labels) or set(labels) & (base.RESERVED | {"replicate"})):
        raise ValueError("Missing or reserved method")
    i = labels.index(MODEL)
    left, right = np.asarray([pair[:2] for pair in spec]).T
    own = (left == i) | (right == i)
    same = left == right
    masks = dict(field=~own, singles=~own & same, pairs=~own & ~same, own_pairs=own & ~same)
    for key, members in families.items():
        if (not isinstance(key, str) or not key or isinstance(members, str)
                or len(set(members)) != len(members) or not set(members) <= set(labels)
                or not set(members)-{MODEL}):
            raise ValueError("Invalid group or no eligible alternative")
        included = np.isin(labels, list(members))
        masks["group:"+key] = ~own & included[left] & included[right]
    return {key: np.flatnonzero(mask).tolist() for key, mask in masks.items()}


def _records(panel, names, groups, draws, weights):
    """Stream fixed alternatives and keep the exact minima at every resample."""
    width = len(panel["counts"])
    denominator = weights @ panel["counts"]

    def columns(indices):
        sampled = (weights @ panel["sums"][:, indices]) / denominator[:, None]
        return np.vstack((panel["points"][indices], panel["omissions"][:, indices], sampled))

    focal = names.index(MODEL)
    chosen = columns([focal])[:, 0]
    masks = np.zeros((len(names), len(groups)), dtype=bool)
    for k, members in enumerate(groups.values()):
        masks[members, k] = True
    minima = np.full((len(chosen), len(groups)), np.inf)
    rivals = np.delete(np.arange(len(names)), focal)
    for i in range(0, len(rivals), 48):
        ids = rivals[i:i+48]
        block = columns(ids)
        for k, selected in enumerate(masks[ids].T):
            if selected.any():
                local = block if selected.all() else block[:, selected]
                np.minimum(minima[:, k], local.min(axis=1), out=minima[:, k])
        labels = [names[j] for j in ids]
        yield from _summaries(labels, chosen, block, labels, [1]*len(ids), width, draws, MODEL)
    wins = panel["winner_indices"]
    omitted = np.take_along_axis(panel["omissions"], panel["omission_indices"], axis=1)
    np.testing.assert_equal(minima[0], panel["points"][wins])
    np.testing.assert_equal(minima[1:width+1], omitted)
    yield from _summaries(list(groups), chosen, minima, [names[j] for j in wins],
                          [len(v) for v in groups.values()], width, draws, MODEL)


def _reference(target, reference, chrom, order, counts, draws, weights):
    """Compare held measurements only with zero. They never enter the forecast bank."""
    width = len(order)
    errors = np.column_stack((abs(target-reference).mean(1), abs(target).mean(1)))
    totals = np.array([errors[chrom == k].sum(0) for k in order])
    rows = np.vstack((np.ones(width), 1.-np.eye(width), weights))
    paired = (rows @ totals) / (rows @ counts)[:, None]
    return next(_summaries(["zero"], paired[:, 0], paired[:, 1:], ["zero"], [1],
                           width, draws, "replicate"))


def score(output, predictions, target, chromosomes, names, label_groups, reference):
    """Return a 709-style summary with named individual, group and reference contrasts."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    labels = list(names)
    p, y, ref = [np.asarray(x, dtype=np.float64) for x in (predictions, target, reference)]
    chrom = np.asarray(chromosomes)
    if (y.ndim != 2 or y.shape[1] not in (2, 4) or ref.shape != y.shape
            or p.shape != (len(labels), *y.shape) or chrom.shape != (len(y),)
            or chrom.dtype.kind != "U" or "" in chrom or len(np.unique(chrom)) < 2
            or not all(np.isfinite(v).all() for v in (p, y, ref))):
        raise ValueError("Incomplete panel, reference or rotations")
    expanded, spec = build_field(labels)
    groups = _groups(labels, label_groups, spec)
    if np.any(p[labels.index("688.zero")] != 0.):
        raise ValueError("Nonzero null control")
    order = np.unique(chrom).tolist()
    panel = base._panel(p, y, chrom, order, spec)
    panel.update(base._selection({MODEL: groups}, panel["points"], panel["omissions"]))
    trigger = panel["points"][labels.index(MODEL)] < min(panel["points"][groups["field"]])
    schedules = [16384, 65536] if trigger else [16384]
    output.mkdir()
    with (output/"losses.npz").open("xb") as f:
        np.savez_compressed(f, **panel)
    base._write(output/"field.json", dict(labels=labels, spec=spec, names=expanded, groups={MODEL: groups},
                label_groups={k: [m for m in labels if m in v] for k, v in label_groups.items()}))
    comparisons = {k: [] for k in [*labels, *groups] if k != MODEL}
    selected, experiment = [], []
    rows = 0
    with (output/"comparisons.jsonl.gz").open("xb") as raw, \
         gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=2, mtime=0) as stream:
        for draws in schedules:
            weights = base._weights(len(order), draws)
            experiment.append(_reference(y, ref, chrom, order, panel["counts"], draws, weights))
            for row in _records(panel, expanded, groups, draws, weights):
                stream.write((json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n").encode())
                key = row["comparison"]
                rows += 1
                if key in comparisons:
                    comparisons[key].append(row)
                if key in groups:
                    selected.append(row)
    files = {}
    for key in ("field.json", "losses.npz", "comparisons.jsonl.gz"):
        with (output/key).open("rb") as f:
            files[key] = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(plan=PLAN, files=files, seed=base.SEED, schedules=schedules,
                  trigger=[MODEL] if trigger else [], genes=len(y), rotations=y.shape[1],
                  chromosomes=order, labels=len(labels), expanded=len(expanded), rows=rows,
                  selected=selected, comparisons=comparisons, reference=experiment)
    base._write(output/"summary.json", report)
    return report


def passes(first, second, comparison="field"):
    """Require strict improvement on both sites. Reject incomplete or mismatched summaries."""
    if ({first["rotations"], second["rotations"]} != {2, 4}
            or first["files"]["field.json"] != second["files"]["field.json"]
            or first["chromosomes"] != second["chromosomes"] or first["genes"] != second["genes"]):
        raise ValueError("Mismatched panels")
    ok = True
    for report in (first, second):
        schedule = [16384, 65536] if report["trigger"] else [16384]
        if (report["plan"] != PLAN or report["seed"] != base.SEED or report["schedules"] != schedule
                or report["trigger"] not in ([], [MODEL])):
            raise ValueError("Invalid comparison schedule")
        for key in {"field", comparison}:
            rows = report["comparisons"].get(key, [])
            if ([r["draws"] for r in rows] != schedule
                    or any(r["model"] != MODEL or r["comparison"] != key
                           or len(r["omissions"]) != len(report["chromosomes"]) for r in rows)):
                raise ValueError("Missing or incomplete comparison")
            for r in rows:
                if key == "field" and r["gain"] > 0 and not report["trigger"]:
                    raise ValueError("Missing required repeat")
                if key == comparison:
                    checks = np.array([r["gain"], r["lower_97_5"], *r["omissions"]], dtype=float)
                    ok &= bool(np.isfinite(checks).all() and (checks > 0).all())
    return ok
