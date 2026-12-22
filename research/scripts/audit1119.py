"""Standalone verification of frozen RNA trial 1114. No scorer or model imports."""

from collections import Counter
import csv
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree


TRIAL = "adapt_0.05"


def controls(names):
    indices = [i for i, name in enumerate(names) if name != TRIAL]
    rows = [(names[i], i, i, 10) for i in indices]
    for i, j in combinations(indices, 2):
        for k in range(1, 10):
            rows.append((f"{names[i]} {10 * k}% + {names[j]} {100 - 10 * k}%", i, j, k))
    return rows


def explicit_mse(predictions, truth, rows):
    # All rows in one stratum share the same gene mask. Construct each
    # two-method estimate directly rather than projecting a loss matrix.
    use = np.isfinite(truth[0])
    if not np.all(np.isfinite(truth) == use) or not np.isfinite(predictions).all():
        raise ValueError("Invalid mask or predictions")
    measured = truth[:, use].ravel()
    forecasts = predictions[:, :, use].reshape(len(predictions), -1)
    scores = []
    for _, i, j, k in rows:
        error = (k * forecasts[i] + (10 - k) * forecasts[j]) * 0.1 - measured
        scores.append((error @ error) / len(error))
    return np.array(scores)


def retrieval(y, p):
    mask = np.isfinite(y[0])

    def unit(v):
        centered = v[:, mask] - np.mean(v[:, mask], axis=1, keepdims=True)
        return centered / np.maximum(np.sqrt((centered**2).sum(1, keepdims=True)), 1e-12)

    similarity = np.einsum("ig,jg->ij", unit(p), unit(y))
    tie = similarity.max(axis=1)[:, None] - similarity <= 1e-10
    return np.mean(np.diag(tie) / tie.sum(axis=1))


def aggregate(values, programs):
    return np.mean(
        [
            np.mean([values[k] for k, p in programs.items() if p == group], axis=0)
            for group in sorted(set(programs.values()))
        ],
        axis=0,
    )


def replicate(x, priors):
    # Solve hidden regression directly. Get the visible leave-one-out weights
    # by zeroing the diagonal of the normalized precision matrix.
    mask = np.isfinite(x[0])
    visible = x[:, mask]
    n = x.shape[1]
    observed = np.flatnonzero(mask)
    designs = [np.broadcast_to(visible.mean(1)[:, None, None], (len(x), 1, n))]
    leave = [(visible.sum(1, keepdims=True) - visible) / (len(observed) - 1)]
    for cov in priors:
        principal = cov[np.ix_(observed, observed)]
        precision = np.linalg.inv(principal)
        projection = -precision / np.diag(precision)
        np.fill_diagonal(projection, 0)
        leave.append(visible @ projection)
        designs.append((visible @ np.linalg.solve(principal, cov[observed, n:]))[:, None, :])
    design = np.stack(leave, axis=-1)
    target = np.concatenate(designs, axis=1)
    anchor = np.zeros(len(designs))
    anchor[1:3] = [0.7, 0.3]
    fits = []
    for row, X, Z in zip(visible, design, target, strict=True):
        penalty = np.sqrt(0.05 * max(1e-12, row @ row))
        lhs = np.vstack((X, penalty * np.eye(len(anchor))))
        rhs = np.r_[row, penalty * anchor]
        fits.append(np.linalg.lstsq(lhs, rhs, rcond=None)[0] @ Z)
    return np.array(fits)


def labels(root):
    # Rebuild only categorical counts. No identities or response values leave the reader.
    counts = {}
    for accession in ["GSE274905", "GSE277402", "GSE327727"]:
        for path in sorted((root / "rna" / accession).glob("*metadata.csv.gz")):
            with gzip.open(path, "rt") as f:
                rows = csv.reader(f)
                keys = next(rows)
                seen = set()
                for row in rows:
                    if row[0] in seen:
                        raise ValueError("Duplicate barcode")
                    seen.add(row[0])
                    if accession == "GSE274905":
                        block, condition = row[2], row[1]
                    elif accession == "GSE277402":
                        block, condition = row[keys.index("sample")], row[keys.index("hormone")]
                        if not row[0].startswith(block + "fil_"):
                            raise ValueError("Library mismatch")
                    else:
                        block, condition = path.name.split("_")[1], row[keys.index("sample_id")]
                    if condition and condition != "unknown":
                        counts.setdefault(block, Counter())[condition] += 1
    return {
        k: [sum(v.values()), sum(n for n in v.values() if n >= 20), sum(n >= 20 for n in v.values())]
        for k, v in counts.items()
    }


def distinct(blocks, rows, atol=1e-10):
    # A match must agree on every measured coordinate. First reject distant
    # entries on a small projection, then compare the entire remaining vector.
    all_values = np.hstack([pred[:, np.isfinite(y)] for y, pred in blocks.values()])

    def blend(index, values):
        _, i, j, k = rows[index]
        return (k * values[i] + (10 - k) * values[j]) / 10

    tree = cKDTree([blend(i, all_values[:, :8]) for i in range(len(rows))])
    repeated = set()
    for i, j in sorted(tree.query_pairs(atol, p=np.inf)):
        if i not in repeated and j not in repeated:
            if np.max(abs(blend(i, all_values) - blend(j, all_values))) <= atol:
                repeated.add(j)
    return len(rows) - len(repeated)


def frames_match(array):
    return not np.isinf(array).any() and np.all(np.isfinite(array) == np.isfinite(array[0]))


def audit(reserve, work):
    def read(stem):
        return json.loads(Path("results", stem + ".json").read_text())

    def checked(path, checksum):
        if sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(path.name)
        return np.load(path, allow_pickle=False)

    issued = read("issued1114")
    reference = read("score1114")
    with checked(work / "dev/covariances.npz", read("learn1113")["checkpoint"]) as saved:
        priors = [
            saved[k]
            for k in (
                "latent",
                "direction",
                "historical",
                "new_assay",
                "all_sources",
                "joint",
                "conservative",
            )
        ]
    counts = labels(reserve)
    if set(counts) != set(issued):
        raise ValueError("Missing or unexpected block")
    programs = {k: q["program"] for k, q in issued.items()}
    assert set(programs) == set(reference["strata"])
    assert set(programs.values()) == set(reference["programs"])
    checks = {}
    names = list(reference["pooled"]["errors"])
    rows = controls(names)
    nom_idx = names.index(TRIAL)
    errors, hits, grids, blocks = {}, {}, {}, {}
    for block, info in issued.items():
        assert counts[block] == [info[v] for v in ("assigned", "eligible_cells", "groups")]

        def load(tag, suffix):
            return checked(work / "rna" / f"{block}_{suffix}", info[tag])

        x = load("input", "input.npy")
        with load("forecasts", "predictions.npz") as archive:
            assert archive.files == names
            forecasts = np.array([archive[v] for v in names])
        reproduced = replicate(x, priors)
        np.testing.assert_allclose(reproduced, forecasts[nom_idx], atol=1e-11, rtol=0)
        np.testing.assert_allclose(
            forecasts[names.index("latent")],
            forecasts[names.index("1105_prior_complete")],
            rtol=0,
            atol=1e-11,
        )
        y = load("held", "held.npy")
        assert x.shape == y.shape == (info["groups"], 512)
        assert frames_match(x) and frames_match(y)
        assert [int(np.isfinite(a).all(0).sum()) for a in (x, y)] == info["coverage"]
        checks[block] = dict(
            assigned=counts[block][0],
            eligible=counts[block][1],
            groups=counts[block][2],
            max_difference=np.max(abs(reproduced - forecasts[nom_idx])),
        )
        errors[block] = np.nanmean((forecasts - y) ** 2, axis=(1, 2))
        hits[block] = np.array([retrieval(y, p) for p in forecasts])
        grids[block] = explicit_mse(forecasts, y, rows)
        blocks[block] = y, forecasts
        print(block, file=sys.stderr, flush=True)

    def verify(selection, expected):
        mse = aggregate(errors, selection)
        rates = aggregate(hits, selection)
        field = aggregate(grids, selection)
        idx = field.argmin()
        name, i, j, k = rows[idx]
        assert len(rows) == expected["controls"] and name == expected["best"]
        winner = aggregate(
            {
                b: retrieval(y, (k * P[i] + (10 - k) * P[j]) / 10)
                for b, (y, P) in blocks.items()
                if b in selection
            },
            selection,
        )
        np.testing.assert_allclose(mse, list(expected["errors"].values()), atol=1e-12, rtol=0)
        np.testing.assert_allclose(rates, list(expected["top1"].values()), atol=1e-12, rtol=0)
        best_credit = max(rate for i, rate in enumerate(rates) if i != nom_idx)
        np.testing.assert_allclose(
            rates[names.index(expected["best_single_retrieval"])], best_credit, rtol=0, atol=1e-12
        )
        metrics = dict(
            relative=mse[nom_idx] / mse[names.index("zero")],
            best_single_credit=best_credit,
            mse=mse[nom_idx],
            best_mse=field[idx],
            gain_pct=100 * (1 - mse[nom_idx] / field[idx]),
            retrieval=rates[nom_idx],
            best_mse_retrieval=winner,
        )
        for key, val in metrics.items():
            np.testing.assert_allclose(val, expected[key], atol=1e-11, rtol=0)
        return dict(**metrics, winner=name)

    pooled = verify(programs, reference["pooled"])
    by_program = {}
    for program, record in reference["programs"].items():
        selection = {k: p for k, p in programs.items() if p == program}
        by_program[program] = verify(selection, record)
    for k, program in programs.items():
        verify({k: program}, reference["strata"][k])
    mean_relative = np.mean([rec["relative"] for rec in by_program.values()])
    np.testing.assert_allclose(mean_relative, reference["mean_relative"], rtol=0, atol=1e-12)
    shared = aggregate(grids, programs).argmin()
    wins = 0
    for program, record in by_program.items():
        subset = {k: p for k, p in programs.items() if p == program}
        value = aggregate(grids, subset)[shared]
        gain = 100 * (1 - record["mse"] / value)
        np.testing.assert_allclose(
            gain, reference["programs"][program]["shared_gain_pct"], atol=1e-11, rtol=0
        )
        wins += int(gain > 0)
        record["gain_vs_shared_pct"] = gain
    passed = bool(
        wins >= 2 and pooled["gain_pct"] >= 2 and pooled["retrieval"] >= pooled["best_mse_retrieval"]
    )
    assert wins == reference["wins_vs_shared"] and passed == reference["passed"]
    n_omitted = 0
    for kind in ("omit_program", "omit_stratum"):
        for removed, record in reference[kind].items():
            subset = {k: p for k, p in programs.items() if removed not in (k, p)}
            trial = aggregate(errors, subset)[nom_idx]
            alternatives = aggregate(grids, subset)
            for label, denominator in [("fixed", alternatives[shared]), ("reselected", alternatives.min())]:
                np.testing.assert_allclose(
                    100 * (1 - trial / denominator), record[f"gain_vs_{label}_pct"], atol=1e-11, rtol=0
                )
            n_omitted += 1
    return dict(
        blocks=checks,
        mean_relative=mean_relative,
        controls=len(rows),
        named_base=len(names) - 1,
        score_sha256=sha256(Path("results/score1114.json").read_bytes()).hexdigest(),
        distinct_at_1e_10=distinct(blocks, rows),
        distinct_base=distinct(blocks, rows[: len(names) - 1]),
        omissions=n_omitted,
        shared_wins=wins,
        adopt=passed,
        duplicate=["1105_prior_complete", "latent"],
        pooled=pooled,
        by_program=by_program,
    )


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), indent=2))
