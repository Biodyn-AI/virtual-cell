"""Independently reconstruct the enrolled physical inputs and the frozen tree predictions."""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import sklearn
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json
from sklearn.ensemble import ExtraTreesRegressor


def align(from_ids, to_ids):
    lookup = {name: index for index, name in enumerate(from_ids)}
    if len(lookup) != len(from_ids) or len(set(to_ids)) != len(to_ids):
        raise ValueError("A duplicate gene prevents independent matching")
    if not set(to_ids).issubset(lookup):
        raise ValueError("A requested gene is unavailable")
    return np.array([lookup[name] for name in to_ids], dtype=int)


def review_arrays(early, local, bank):
    ids, role = early["ids"], early["anchor"]
    order = align(local["ids"], ids)
    if len(order) != len(local["ids"]) or not np.array_equal(
        role, local["anchor"][order]
    ):
        raise ValueError("Early and calibration enrollment differ")
    late, count = local["physical"][order], local["count"][order]
    if np.isfinite(late[~role]).any() or np.any(count[~role]):
        raise ValueError("A held measurement entered the calibration file")
    qc = np.array(
        [
            int(
                hashlib.sha256(
                    ("vhcell-turnover-f16/" + g.upper()).encode()
                ).hexdigest(),
                16,
            )
            % 4
            == 0
            for g in ids
        ]
    )
    if not np.array_equal(qc, role):
        raise ValueError("A gene was not assigned its predetermined role")
    physical = early["physical"]
    if not np.array_equal(
        np.isfinite(physical), early["count"] >= 2
    ) or not np.array_equal(np.isfinite(late), count >= 2):
        raise ValueError("Protein fractions and distinct-backbone counts disagree")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = np.nanmedian(physical, axis=-1)
        final = np.nanmedian(late, axis=-1)
    fit = role & np.isfinite(final).all(axis=1)
    if (
        not np.isfinite(q).all()
        or set(ids[fit]) != set(bank["anchors"])
        or set(ids[~role]) != set(bank["ids"])
    ):
        raise ValueError("Issue bank missed an early or calibration gene")
    ix = align(bank["ids"], ids[~role])
    d = final[fit, 1] - final[fit, 0]
    first, second = q[:, 0], q[:, 1]
    last = np.column_stack((second, second[:, 1] - second[:, 0]))
    both = np.column_stack(
        (first, second, first[:, 1] - first[:, 0], second[:, 1] - second[:, 0])
    )
    matrix = {
        "ablation/second_fraction": last,
        "ablation/two_fraction": both,
        "ablation/second_abundance": np.column_stack((last, early["abundance"])),
        "ablation/two_abundance": np.column_stack((both, early["abundance"])),
        "direct/forest_96": np.column_stack(
            (
                both,
                early["abundance"],
                early["slopes"],
                early["raw_slopes"],
                early["slope_support"],
            )
        ),
    }
    count_query = int((~role).sum())
    recreated = {
        "null/zero": np.zeros(count_query),
        "null/median": np.full(count_query, np.median(d)),
        "null/mean": np.full(count_query, np.mean(d)),
    }
    for key, raw in matrix.items():
        # Calculate the reference only from actually observed calibration proteins.
        filled = raw.copy()
        for j in range(raw.shape[1]):
            good = np.isfinite(raw[:, j])
            valid = raw[good & fit, j]
            filled[~good, j] = np.median(valid) if len(valid) else 0
        X = np.column_stack((filled, ~np.isfinite(raw)))
        forest = ExtraTreesRegressor(
            n_estimators=96,
            min_samples_leaf=6,
            max_features=0.8,
            random_state=45,
            n_jobs=1,
        )
        recreated[key] = forest.fit(X[fit], d).predict(X[~role])
    names = bank["names"].tolist()
    error = {
        k: float(np.max(np.abs(v - bank["values"][ix, names.index(k)])))
        for k, v in recreated.items()
    }
    if max(error.values()) > 1e-10:
        raise ValueError(
            "Independent physical-input reconstruction differs from issued forecasts: "
            + str(error)
        )
    return {
        "enrolled": len(ids),
        "early_eligible_query_genes": count_query,
        "predetermined_calibration_genes": int(role.sum()),
        "observed_calibration_genes": int(fit.sum()),
        "early_fractions_by_time_arm": np.isfinite(physical).sum(axis=(0, 3)).tolist(),
        "calibration_fractions_by_arm": np.isfinite(late).sum(axis=(0, 2)).tolist(),
        "both_arms_with_finite_matched_old_slopes": int(
            np.isfinite(early["slopes"]).all(axis=1).sum()
        ),
        "field_count_before_missingness_flags": {
            k: v.shape[1] for k, v in matrix.items()
        },
        "max_abs_difference": error,
        "local_sklearn": sklearn.__version__,
    }


def review(root, site):
    paths = [
        root / (site + "_early.npz"),
        root / (site + "_local.npz"),
        root / "models" / (site + "_classical.npz"),
    ]
    for path, key in zip(
        paths, ["input_sha256", "sha256", "numeric_sha256"], strict=True
    ):
        if digest(path) != json.loads(path.with_suffix(".json").read_text())[key]:
            raise ValueError("A source or forecast hash differs")
    with (
        np.load(paths[0]) as early,
        np.load(paths[1]) as local,
        np.load(paths[2]) as predictions,
    ):
        out = review_arrays(early, local, predictions)
    out.update(
        site=site,
        family=55,
        input_sha256={p.name: digest(p) for p in paths},
        issued_host=json.loads(paths[2].with_suffix(".json").read_text())["host"],
    )
    save_json(root / "checks" / ("independent_" + site + "_forest.json"), out)
    print(
        site,
        out["early_eligible_query_genes"],
        max(out["max_abs_difference"].values()),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=("zurich", "dundee"))
    args = cli.parse_args()
    review(args.root, args.site)
