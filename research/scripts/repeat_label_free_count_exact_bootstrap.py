"""Re-select the strongest competing count predictor across exact acquisition-date resamples."""

import argparse
import itertools
import json
from math import comb, factorial
from pathlib import Path

import numpy as np
from scipy.stats import binom


def date_losses(predictions, observed, dates, nominee):
    estimates, y, dates = map(np.asarray, (predictions, observed, dates))
    if (
        estimates.ndim != 2
        or estimates.shape[0] < 2
        or estimates.shape[1:] != y.shape
        or dates.shape != y.shape
    ):
        raise ValueError("Original field measurements, dates and estimates must agree")
    if not all(
        np.isfinite(v).all() and (v >= 0).all() for v in (estimates, y)
    ) or not 0 <= nominee < len(estimates):
        raise ValueError("Invalid source counts or nominee")
    absolute = np.abs(np.log2(1 + estimates) - np.log2(1 + y))
    differences = np.delete(absolute - absolute[nominee], nominee, axis=0)
    groups = np.unique(dates)
    return np.array([differences[:, dates == d].sum(1) for d in groups]), np.array(
        [(dates == d).sum() for d in groups]
    )


def bootstrap(differences, sizes, tail, draws=1_000_000, seed=540054):
    n, rivals = differences.shape
    if (
        n < 2
        or rivals < 1
        or sizes.shape != (n,)
        or not np.isfinite(differences).all()
        or np.any(sizes <= 0)
        or not 0 < tail < 0.5
    ):
        raise ValueError("Invalid physical loss matrix, group sizes or inference tail")
    exact = n <= 12
    count = comb(2 * n - 1, n - 1) if exact else draws
    margins = np.empty(count)
    weights = np.empty(count, dtype=np.int64) if exact else None
    if exact:
        # Stars-and-bars enumerates the distinct date multiplicities. Every
        # vector has n! / product(weight!) ordered samples of equal probability.
        splits = itertools.combinations(range(2 * n - 1), n - 1)
        facts = np.array([factorial(k) for k in range(n + 1)], dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
    for begin in range(0, count, 2048):
        end = min(count, begin + 2048)
        if exact:
            separators = np.asarray(
                list(itertools.islice(splits, end - begin)), dtype=np.int16
            )
            allocation = np.diff(separators, axis=1, prepend=-1, append=2 * n - 1) - 1
            weights[begin:end] = facts[n] // np.prod(facts[allocation], axis=1)
        else:
            allocation = rng.multinomial(n, np.full(n, 1 / n), size=end - begin)
        margins[begin:end] = np.min(allocation @ differences, axis=1) / (
            allocation @ sizes
        )

    index = np.argsort(margins, kind="stable")
    ordered = margins[index]
    if exact:
        cumulative = np.cumsum(weights[index])
        total = n**n
        if cumulative[-1] != total:
            raise ValueError("Ordered bootstrap samples do not total n^n")

        def quantile(p):
            k = int(np.floor((total - 1) * p))
            return float(ordered[np.searchsorted(cumulative, k + 1)])

        output = {
            "allocations": count,
            "ordered_resamples": total,
            "nonpositive_ordered": int(weights[margins <= 0].sum()),
        }
    else:

        def quantile(p):
            return float(ordered[int(np.floor((count - 1) * p))])

        lo, hi = binom.ppf([0.025, 0.975], count, tail).astype(int)
        output = {
            "draws": count,
            "seed": seed,
            "nonpositive_draws": int(np.sum(margins <= 0)),
            "lower_quantile_mc95": [
                float(ordered[lo - 1]) if lo > 0 else None,
                float(ordered[hi]) if hi < count else None,
            ],
            "order_statistics_mc95": [int(lo), int(hi + 1)],
        }
    output.update(
        dates=n,
        rivals=rivals,
        one_sided_tail=tail,
        lower=quantile(tail),
        q025=quantile(0.025),
        median=quantile(0.5),
        q975=quantile(0.975),
    )
    return output


def study(jump, published):
    from repeat_label_free_count_issue import digest, protected_json
    from repeat_label_free_count_jump_gate import verify_release

    seal = verify_release(jump)
    source = jump / "source_release/physical_counts.json"
    truth = json.loads(source.read_text())
    if truth["joint_forecast_sha256"] != seal:
        raise ValueError("Physical count and original numerical seal differ")
    nominee = json.loads((jump / "joint_numeric_seal.json").read_text())["nominee"]
    with_publication = jump / "literature/aisegcell"
    cells = {}
    for site in [5, 10]:
        rows = [r for r in truth["measurements"] if r["site"] == site]
        ids = [r["id"] for r in rows]
        primary = jump / "issued" / str(site) / "forecasts.npz"
        with np.load(primary, allow_pickle=False) as p:
            if p["ids"].tolist() != ids:
                raise ValueError("Original field order differs")
            names, values = p["names"].tolist(), p["values"]
        if published:
            extra = with_publication / "banks" / str(site) / "forecasts.npz"
            if (
                digest(extra)
                != json.loads((with_publication / "seal.json").read_text())["banks"][
                    str(site)
                ]
            ):
                raise ValueError("Published nuclear model changed")
            with np.load(extra, allow_pickle=False) as p:
                if p["ids"].tolist() != ids:
                    raise ValueError("Published field order differs")
                names += ["aisegcell/" + k for k in p["names"]]
                values = np.vstack((values, p["values"]))
        dates = [r["date"] for r in rows]
        if len(set(dates)) != {5: 19, 10: 12}[site] or len(names) != len(set(names)):
            raise ValueError("Physical cohort or competitors differ")
        cells[str(site)] = {}
        for endpoint in ["count", "including_edges"]:
            diff, size = date_losses(
                values, [r[endpoint] for r in rows], dates, names.index(nominee)
            )
            cells[str(site)][endpoint] = bootstrap(
                diff, size, 0.05 / (54 * 55 * 2), seed=540054 + site
            )
    suffix = "with_aisegcell" if published else "primary"
    protected_json(
        jump / f"exact_bootstrap_{suffix}.json",
        {
            "nominee": nominee,
            "source_sha256": digest(source),
            "primary_seal": seal,
            "sites": cells,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jump", type=Path)
    p.add_argument("--published", action="store_true")
    args = p.parse_args()
    study(args.jump, args.published)
