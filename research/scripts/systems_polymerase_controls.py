"""Empirical controls for study 686 using the nuclear time series only."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from scripts.systems_promoters_issue import REPO, digest, guard, resources
from vhcell.systems_cell import CLOCKS

PLAN = "6875fc87206713ea136bab097199014a669bb6b5c2f1ec808e207d1756320802"
SOURCE = "fb63cd58af42be7669510aab89d0857268d539f3cae33fd32950beff72394e2f"
AXIS = "28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264"
NAMES = ("zero", "promoter", "early", "full", "distal", "acetyl", "full05", "full10",
         "full25", "full50", "past", "full_alt", "early_centered", "full_centered",
         "reliability", "reliability_lag", "trees_pol", "trees_ac", "trees_centered",
         "trees_quarter", "trees_lag", "trees_fade")
SOURCE_LAYOUT = {
    "polymerase": (["promoter", "early_body", "full_body", "distal"], [0, 0, 20, 20, 60, 60],
                   [2467770, 2467771, *range(2467776, 2467780)]),
    "histone": (["acetyl"], [0, 0, 20, 40, 60, 120, 240], [2474888, 2474889, *range(2474895, 2474900)]),
}
CODE = ("scripts/systems_polymerase_controls.py", "tests/test_systems_polymerase_controls.py",
        "src/vhcell/systems_cell.py", "scripts/systems_promoters_issue.py", "scripts/systems_cell_issue.py",
        "scripts/systems_proteostasis_issue.py")


def verify(bank, genes, assay):
    """Recompute both nuclear effects without using the 681 parser or reducer."""
    windows, minutes, samples = SOURCE_LAYOUT[assay]
    for key, expected in (("genes", genes), ("names", windows), ("minutes", minutes),
                          ("samples", [f"GSM{i}" for i in samples])):
        np.testing.assert_array_equal(bank[key], expected)
    counts, length = bank["counts"], bank["length"]
    shape = (len(windows), len(genes), len(minutes))
    if (counts.shape != shape or length.shape != shape[:2] or np.any(length < 0)
            or np.any(counts < 0) or np.any(np.isinf(counts))):
        raise ValueError("Invalid nuclear measurements")
    np.testing.assert_array_equal(np.isnan(counts), np.broadcast_to(length[..., None] == 0, shape))
    gap = 0.
    for key, scale in (("log2fc", 15.e6 / bank["depth"]), ("sensitivity", bank["alternative"])):
        if scale.shape != (len(minutes),) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Invalid scaling")
        means = []
        for t in sorted(set(minutes)):
            columns = [counts[..., i] * scale[i] for i, minute in enumerate(minutes) if t == minute]
            means.append(np.log1p(sum(columns) / len(columns)))
        check = np.stack([(m - means[0]) / np.log(2.) for m in means[1:]], axis=-1)
        np.testing.assert_allclose(check, bank[key], rtol=0., atol=1.e-12)
        gap = max(gap, float(np.nanmax(np.abs(check - bank[key]))))
    return gap


def trace(values, minutes=(20, 60), *, step=False, lag=0, fade=False):
    """Map available anchors onto the common clocks, with no change before zero."""
    knots = np.array([0, *minutes])
    at = np.maximum(0, np.asarray(CLOCKS) - lag)
    values = np.column_stack((np.zeros(len(values)), np.nan_to_num(values))).T
    left = np.searchsorted(knots, at, side="right") - 1
    curve = values[left]
    if not step:
        mid = left < len(minutes)
        lo = left[mid]
        w = (at[mid] - knots[lo]) / (knots[lo + 1] - knots[lo])
        curve[mid] += w[:, None] * (values[lo + 1] - values[lo])
    if fade:
        curve *= np.exp2(-np.maximum(0, at - knots[-1])[:, None] / 120.)
    return curve


def folds(chromosomes):
    number = {str(i): i for i in range(1, 23)}
    number.update(X=23, Y=24)
    return np.array([number.get(c, 0) % 4 for c in chromosomes])


def reliable(ratios, counts, groups):
    """Estimate the reliability of the average of two exchangeable nuclear replicates."""
    ok = np.isfinite(ratios).all(axis=(1, 2))
    changes = np.zeros(ratios.shape[:2])
    gap = 0.
    for t in range(2):
        band = np.digitize(counts[:, [0, t + 1]].mean(axis=(1, 2)), [5., 15., 50., 150.])
        for h in range(4):
            training = ok & (groups != h)
            centered = ratios[:, t] - np.median(ratios[training, t], axis=0)
            for b in range(5):
                use = training & (band == b)
                a, c = centered[use if use.sum() >= 32 else training].T
                energy = np.sum(a*a + c*c)
                r = np.clip(2 * np.sum(a*c) / energy, 0., 1.) if energy else 0.
                weight = 2 * r / (1 + r)
                # Independent check from the power of the split mean and half-difference.
                mean_power = np.sum(np.square((a + c) / 2))
                noise = np.sum(np.square((a - c) / 2))
                replay = max(0., 1 - noise / mean_power) if mean_power else 0.
                gap = max(gap, abs(float(weight - replay)))
                held = ok & (groups == h) & (band == b)
                changes[held, t] = weight * centered[held].mean(axis=-1)
    return changes, gap


def pol_counts(pol):
    # The last axis indexes the two columns at each time. Do not mix the splits.
    return (pol["counts"] * (15.e6 / pol["depth"])).reshape(4, -1, 3, 2)


def features(pol, mark, split):
    """Expose just one Pol II replicate in the explanatory variables."""
    design = []
    for counts, length in zip(pol_counts(pol)[..., split], pol["length"], strict=True):
        response = np.log2((1 + counts[:, 1:]) / (1 + counts[:, :1]))
        design.extend([response, np.log1p(counts[:, 0]), np.log1p(length), length > 0])
    if mark is not None:
        baseline = (mark["counts"][0, :, :2] * (15.e6 / mark["depth"][:2])).mean(axis=-1)
        length = mark["length"][0]
        design.extend([mark["log2fc"][0], np.log1p(baseline), np.log1p(length), length > 0])
    return np.nan_to_num(np.column_stack(design))


def replay_trees(model, x):
    """Visit nodes directly on a held subset, independently of sklearn's predict path."""
    inputs = x.astype(np.float32)
    total = np.zeros((len(x), 2))
    for estimator in model.estimators_:
        tree = estimator.tree_
        for i, row in enumerate(inputs):
            node = 0
            while tree.children_left[node] != -1:
                child = tree.children_left if float(row[tree.feature[node]]) <= tree.threshold[node] else tree.children_right
                node = child[node]
            total[i] += tree.value[node, :, 0]
    return total / len(model.estimators_)


def fit_split(x, complement, groups, split):
    available = x.any(axis=1)
    fitted = np.zeros_like(complement)
    gap = 0.
    for h in range(4):
        resources()
        train = (groups != h) & np.isfinite(complement).all(axis=1)
        test = np.flatnonzero((groups == h) & available)
        if not len(test) or train.sum() < 32 or not available[train].all():
            raise ValueError("Invalid chromosome holdout")
        model = ExtraTreesRegressor(n_estimators=64, min_samples_leaf=16, max_features=1.,
                                    bootstrap=False, random_state=68600 + 2*h + split, n_jobs=1)
        model.fit(x[train], complement[train])
        fitted[test] = model.predict(x[test])
        checked = test[np.linspace(0, len(test)-1, min(32, len(test)), dtype=int)]
        gap = max(gap, float(np.max(np.abs(fitted[checked] - replay_trees(model, x[checked])))))
    return fitted, gap


def forecast(pol, mark, chromosomes):
    groups = folds(chromosomes)
    promoter, early, full, distal = pol["log2fc"]
    counts = pol_counts(pol)[2]
    ratios = np.log2((1 + counts[:, 1:]) / (1 + counts[:, :1]))
    repeat, rgap = reliable(ratios, counts, groups)
    trees, tgap = [], 0.
    for chromatin in (None, mark):
        pair = []
        for split in (0, 1):
            x = features(pol, chromatin, split)
            fitted, error = fit_split(x, ratios[..., 1 - split], groups, split)
            tgap = max(tgap, error)
            pair.append(fitted)
        trees.append(np.mean(pair, axis=0))
    observed = pol["length"][2] > 0
    supported = pol["length"].any(axis=0) | (mark["length"][0] > 0)
    centered = (trees[1] - np.median(trees[1][observed], axis=0)) * supported[:, None]
    body = trace(full)
    hybrid = trace(centered)
    rna = np.stack([
        np.zeros_like(body), trace(promoter), trace(early), body, trace(distal),
        trace(mark["log2fc"][0], (20, 40, 60, 120, 240)), .05*body, .1*body, .25*body, .5*body,
        trace(full, step=True), trace(pol["sensitivity"][2]), trace(early - np.nanmedian(early, axis=0)),
        trace(full - np.nanmedian(full, axis=0)), trace(repeat), trace(repeat, lag=20),
        trace(trees[0]), trace(trees[1]), hybrid, .25*hybrid, trace(centered, lag=20), trace(centered, fade=True)
    ])
    if (rna.shape != (len(NAMES), len(CLOCKS), len(groups)) or rna.dtype != np.float64
            or not np.isfinite(rna).all() or rna[:, 0].any() or rna[:, :, ~supported].any()
            or len(set(NAMES)) != len(NAMES) or max(tgap, rgap) > 1.e-12):
        raise ValueError("Forecast verification failed")
    return rna, dict(weight_error=rgap, tree_error=tgap)


def issue(source, axis, output):
    resources()
    receipt = source/"issued.json"
    files = {a: source/(a + ".npz") for a in SOURCE_LAYOUT}
    payload = output/"forecasts.npz"
    plan = REPO/"docs/repeat_systems_polymerase_controls_plan.md"
    sys.addaudithook(guard([receipt, *files.values(), axis, payload, output/"issued.json",
                            plan, *(REPO/key for key in CODE)]))
    if (digest(receipt), digest(axis), digest(plan)) != (SOURCE, AXIS, PLAN):
        raise ValueError("Unpinned input or registration")
    upstream = json.loads(receipt.read_bytes())
    if upstream["study"] != 681 or upstream["pins"]["metadata.npz"] != AXIS:
        raise ValueError("Incorrect source release")
    code = {k: digest(REPO/k) for k in CODE}
    with np.load(axis) as meta:
        genes, chrom = meta["genes"], meta["chromosome"]
    if genes.shape != chrom.shape or len(genes) != 19301 or len(set(genes)) != len(genes):
        raise ValueError("Coding axis changed")
    banks, errors = {}, {}
    for assay, path in files.items():
        if digest(path) != upstream["files"][path.name]:
            raise ValueError("Nuclear archive changed")
        with np.load(path) as bank:
            banks[assay] = dict(bank)
        errors[assay] = verify(banks[assay], genes, assay)
    print("Replayed nuclear inputs", errors, flush=True)
    rna, checks = forecast(banks["polymerase"], banks["histone"], chrom)
    arrays = dict(genes=genes, minutes=np.asarray(CLOCKS), names=np.asarray(NAMES), rna=rna)
    if any(digest(REPO/k) != v for k, v in code.items()):
        raise ValueError("Code changed")
    output.mkdir()
    with payload.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(payload) as replay:
        if set(replay.files) != set(arrays):
            raise ValueError("Incorrect serialized fields")
        for key, value in arrays.items():
            np.testing.assert_array_equal(replay[key], value)
    record = dict(study=686, plan=PLAN, source=SOURCE, axis=AXIS, code=code, methods=NAMES,
                  minutes=CLOCKS, shape=rna.shape, input_errors=errors, checks=checks,
                  files={payload.name: digest(payload)})
    with (output/"issued.json").open("x") as stream:
        print(json.dumps(record, indent=2, allow_nan=False), file=stream)
    print("Verified", checks, digest(output/"issued.json"))


if __name__ == "__main__":
    issue(*map(Path, sys.argv[1:]))
