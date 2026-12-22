"""Audit two-hour single-cell growth forecasts from their frozen banks and released physical masses."""

import argparse
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import sys
import tarfile
import numpy as np
import pandas as pd


def assay_means(frame, errors):
    table = pd.DataFrame(errors)
    for k in ("acquisition", "well", "lineage"):
        table[k] = frame[k].to_numpy()
    by_lineage = table.groupby(["acquisition", "well", "lineage"], sort=True).mean()
    by_well = by_lineage.groupby(level=[0, 1]).mean()
    by_date = by_well.groupby(level=0).mean()
    return by_date.index.tolist(), by_date.to_numpy()


def date_interval(errors, nominee, alpha):
    # Enumerate unordered samples lexicographically, weighting each by the number of ordered samples.
    n = len(errors)
    rivals = np.arange(errors.shape[1]) != nominee
    contrasts = errors[:, rivals] - errors[:, nominee, None]
    index = itertools.combinations_with_replacement(range(n), n)
    values = []
    frequencies = []
    factorial = np.array([math.factorial(i) for i in range(n + 1)], dtype=np.int64)
    while True:
        batch = list(itertools.islice(index, 1024))
        if not batch:
            break
        sample = np.asarray(batch)
        counts = np.stack([(sample == i).sum(axis=1) for i in range(n)], axis=1)
        values.extend((counts @ contrasts / n).min(axis=1))
        frequencies.extend(factorial[n] // factorial[counts].prod(axis=1))
    v = np.asarray(values)
    w = np.asarray(frequencies)
    if w.sum() != n**n:
        raise ValueError("Incomplete independent date enumeration")
    order = np.argsort(v)
    return v[
        order[
            np.searchsorted(
                np.cumsum(w[order]), np.array([alpha, 0.025, 0.975]) * w.sum()
            )
        ]
    ].tolist()


def compare(seal_bytes, rows_bytes, bank_bytes, truth_bytes, site):
    seal = json.loads(seal_bytes)
    bank_file, expected = seal["forecast_banks_sha256"][site]
    if (
        hashlib.sha256(bank_bytes).hexdigest() != expected
        or hashlib.sha256(rows_bytes).hexdigest()
        != seal["dependencies_sha256"]["model_rows.csv.gz"]
    ):
        raise ValueError("Independent source reviewer received different sealed inputs")
    registry = pd.read_csv(
        io.BytesIO(rows_bytes),
        compression="gzip",
        keep_default_na=False,
        float_precision="round_trip",
    )
    registry = registry[
        (registry.study == site) & (registry.role != "calibration")
    ].copy()
    physical = pd.read_csv(io.BytesIO(truth_bytes), float_precision="round_trip")
    if (
        not set(registry.track_id) <= set(physical.track_id)
        or physical.track_id.duplicated().any()
        or registry.track_id.duplicated().any()
    ):
        raise ValueError("Physical original and issued track membership differ")
    indexed = physical.set_index("track_id").loc[registry.track_id]
    measured = indexed.mass_at_4h.to_numpy(float)
    eligible = np.isfinite(measured) & (measured > 0)
    with np.load(io.BytesIO(bank_bytes)) as bank:
        if not np.array_equal(bank["ids"], registry.track_id):
            raise ValueError("Changed forecast order")
        names = bank["names"].tolist()
        late = bank["late_mass_pg"]
        logged = bank["values"]
    baseline = registry.mass4.to_numpy()
    if not np.allclose(late, baseline[:, None] * 2**logged, rtol=1e-10, atol=1e-9):
        raise ValueError("Physical forecasts disagree between units")
    report = {
        "joint_sha256": hashlib.sha256(seal_bytes).hexdigest(),
        "bank": bank_file,
        "truth_sha256": hashlib.sha256(truth_bytes).hexdigest(),
        "methods": len(names),
        "site": site,
        "eligible": int(eligible.sum()),
        "physical_source_rows_outside_issued_cohort": len(physical) - len(registry),
        "issued": len(registry),
        "scales": {},
    }
    for scale, error in (
        ("pg", np.abs(late[eligible] - measured[eligible, None])),
        (
            "log2",
            np.abs(
                logged[eligible]
                - np.log2(measured[eligible] / baseline[eligible])[:, None]
            ),
        ),
    ):
        dates, by_date = assay_means(registry.loc[eligible], error)
        mae = by_date.mean(0)
        j = names.index(seal["nominee"])
        report["scales"][scale] = {
            "mae": dict(zip(names, mae.tolist(), strict=True)),
            "date_errors": dict(zip(dates, by_date.tolist(), strict=True)),
            "method_order": names,
            "dates_exact": date_interval(by_date, j, seal["family_alpha"]),
        }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site")
    p.add_argument("root", type=Path, nargs="?")
    p.add_argument("truth", type=Path, nargs="?")
    a = p.parse_args()
    if a.root:
        fields = [
            (a.root / "joint_seal.json").read_bytes(),
            (a.root / "model_rows.csv.gz").read_bytes(),
            (a.root / (a.site + "_forecasts.npz")).read_bytes(),
            a.truth.read_bytes(),
        ]
    else:
        with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as t:
            members = {m.name: t.extractfile(m).read() for m in t}
        fields = [members[k] for k in ("seal", "rows", "bank", "truth")]
    print(json.dumps(compare(*fields, a.site), allow_nan=False))
