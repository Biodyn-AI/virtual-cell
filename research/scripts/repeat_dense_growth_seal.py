"""Nominate from complete historical institutions and seal full and conditional 72-hour forecasts."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from repeat_dense_growth_fit import FOLDS, RECEIVERS, read_csv

PUBLIC = ("boosted", "tabdpt", "kumo_small", "kumo_medium", "kumo_large")
CANDIDATES = (
    "kinetic/capacity_drug_transient",
    "kinetic/adapted_landmark",
    "full/all/ridge_10.0/residual",
    "fusion/history_local",
    *(
        f"fusion/{component}/{weight}"
        for component in ("direct", "landmark")
        for weight in (0.25, 0.5, 0.75)
    ),
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, info):
    payload = json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != payload:
        raise ValueError(
            "Refusing to overwrite an existing scientific receipt " + str(path)
        )
    if not path.exists():
        path.write_text(payload)


def combine(stage, fold, external):
    paths = []
    forecasts = {}
    ids = None

    def add(part, prefix):
        nonlocal ids
        path = stage / "parts" / (fold + "_" + part + ".npz")
        with np.load(path, allow_pickle=False) as z:
            local = z["ids"].astype(str)
            names = z["names"].tolist()
            v = z["values"]
            if (
                len(set(local)) != len(local)
                or len(set(names)) != len(names)
                or v.shape != (len(local), len(names))
            ):
                raise ValueError("Invalid bank " + str(path))
            if ids is None:
                ids = local
            index = {k: i for i, k in enumerate(local)}
            if set(index) != set(ids) or not np.isfinite(v).all():
                raise ValueError("Unmatched or incomplete bank " + str(path))
            v = v[[index[k] for k in ids]]
            for i, n in enumerate(names):
                key = prefix + n
                if key in forecasts:
                    raise ValueError("Repeated method " + key)
                forecasts[key] = v[:, i]
        paths.append(path)

    add("native", "")
    add("treatment", "")
    for mode in ("full", "landmark"):
        for engine in ("classical", "tabicl", *(PUBLIC if external else ())):
            add(mode + "_" + engine, mode + "/")
    if external:
        for alg in ("legacy", "chronos2", "chronos3", "trajectory"):
            add(alg, "")
        add("geometry_tabicl", "geometry/")
        for subset in ("history", "local"):
            add("landmark_" + subset + "_tabicl", "landmark_" + subset + "/")
    kine = forecasts["kinetic/capacity_drug_transient"]
    direct = forecasts["full/tabicl/direct/median"]
    local = (
        forecasts["full/tabicl/residual/median"]
        + forecasts["landmark/tabicl/direct/median"]
    ) / 2
    forecasts["fusion/history_local"] = (
        forecasts["full/all/ridge_10.0/residual"]
        + forecasts["landmark/both/ridge_10.0/residual"]
        + forecasts["kinetic/adapted_landmark"]
    ) / 3
    for name, p in (("direct", direct), ("landmark", local)):
        for w in (0.25, 0.5, 0.75):
            key = f"fusion/{name}/{w}"
            forecasts[key] = kine * w + p * (1 - w)
            if external:
                for ablation, alt in (
                    ("no_capacity", "transient/drug_state_shrunk"),
                    ("no_transient", "peer/logistic/shared_hindcast"),
                ):
                    forecasts[key + "/" + ablation] = forecasts[alt] * w + p * (1 - w)
                forecasts[key + "/no_physical_pool"] = (
                    w
                    * (
                        forecasts["logistic/individual_hindcast"]
                        + forecasts["transient/drug_state_shrunk"]
                    )
                    / 2
                    + (1 - w) * p
                )
                if name == "landmark":
                    # Raw three-clock landmark features are unchanged; remove kinetics from the full model and explicit kinetic branch.
                    forecasts[key + "/matched_no_kinetics"] = (
                        w * forecasts["last_day"]
                        + (1 - w)
                        * (
                            forecasts["geometry/tabicl/residual/median"]
                            + forecasts["landmark/tabicl/direct/median"]
                        )
                        / 2
                    )
                    # Swap only the direct-landmark component; each keep/remove comparison has the same queries and weights.
                    for unique_part, retained in (
                        ("without_local_supervision", "history"),
                        ("local_landmark_only", "local"),
                    ):
                        branch = (
                            forecasts["full/tabicl/residual/median"]
                            + forecasts[
                                "landmark_" + retained + "/tabicl/direct/median"
                            ]
                        ) / 2
                        forecasts[key + "/" + unique_part] = kine * w + branch * (1 - w)
                # Remove all engineered dynamics from the learned model as well as the kinetic branch.
                forecasts[key + "/shape_only"] = (
                    w * forecasts["last_day"]
                    + (1 - w) * forecasts["geometry/tabicl/direct/median"]
                )
    if external:
        public = [
            forecasts[f"{m}/{engine}/direct/median"]
            for m in ("full", "landmark")
            for engine in ("tabicl", "tabdpt", "kumo_large")
        ]
        forecasts["ensemble/public_direct_median"] = np.median(public, axis=0)
        forecasts["ensemble/time_foundations"] = (
            forecasts["chronos2/five_clocks/independent/log/median"]
            + forecasts["chronos3/five_clocks/independent/log/median"]
        ) / 2
        forecasts["ensemble/raw_learners"] = (
            forecasts["geometry/tabicl/direct/median"]
            + forecasts["landmark/all/knn_15/direct"]
        ) / 2
    return ids, forecasts, paths


def balanced(group, loss):
    by_plate = []
    for _, q in group.groupby("plate", sort=False):
        by_plate.append(
            np.mean(
                [
                    loss[np.asarray(j)].mean(axis=0)
                    for j in q.groupby("drug", sort=False).groups.values()
                ],
                axis=0,
            )
        )
    return np.mean(by_plate, axis=0)


def nominate(stage):
    g = read_csv(stage / "development/groups.csv.gz").set_index(
        "group_id", verify_integrity=True
    )
    by_inst = {}
    refs = {}
    for fold in [f for f in FOLDS if f not in RECEIVERS]:
        ids, bank, paths = combine(stage, fold, False)
        sample = g.loc[ids].reset_index()
        select = sample.dose.gt(0).to_numpy()
        sample = sample[select].reset_index(drop=True)
        if not sample.is_history.all():
            raise ValueError("A receiving outcome entered developmental selection")
        y = np.log2((sample.count72.to_numpy() + 1) / (sample.count48.to_numpy() + 1))
        names = [*CANDIDATES, "last_day"]
        pred = np.column_stack([bank[n][select] for n in names])
        pred = np.maximum(-np.log2(sample.count48.to_numpy() + 1)[:, None], pred)
        by_inst.setdefault(sample.institution.iloc[0], []).append(
            balanced(sample, abs(pred - y[:, None]))
        )
        refs.update({str(p.relative_to(stage)): digest(p) for p in paths})
    ratios = {n: [] for n in CANDIDATES}
    scores = {}
    for inst, parts in sorted(by_inst.items()):
        mae = np.mean(parts, axis=0)
        scores[inst] = dict(zip(names, map(float, mae)))
        for j, n in enumerate(CANDIDATES):
            ratios[n].append(float(mae[j] / mae[-1]))
    winner = min(
        CANDIDATES,
        key=lambda n: (max(ratios[n]), np.mean(ratios[n]), CANDIDATES.index(n)),
    )
    info = {
        "nominee": winner,
        "frozen_candidates": CANDIDATES,
        "protocol_averaged_institution_mae": scores,
        "ratios_to_last_day": ratios,
        "hashes": refs,
        "historical_physical_sha256": digest(
            stage / "development/historical_physical.csv.gz"
        ),
        "excluded_sources": "HTS001, HTS007 and HTS031; no Vanderbilt, London or Côte receiving outcomes",
    }
    save_json(stage / "nomination.json", info)
    return info


def seal(stage, source):
    choice = nominate(stage)
    enrolled = read_csv(source / "target_groups.csv")
    ids = enrolled.group_id.to_numpy(str)
    methods = {}
    dep = []
    previous = None
    for fold in RECEIVERS:
        local, fits, paths = combine(stage, fold, True)
        if previous is not None and set(fits) != previous:
            raise ValueError("Unequal complete method fields")
        previous = set(fits)
        rows = enrolled.set_index("group_id").loc[local]
        if set(rows.site) != {FOLDS[fold]}:
            raise ValueError("Mixed receiving studies")
        source_index = {k: i for i, k in enumerate(ids)}
        ix = [source_index[k] for k in local]
        for name, val in fits.items():
            dest = methods.setdefault(name, np.full(len(ids), np.nan))
            dest[ix] = val
        dep.extend(paths)
    if any(not np.isfinite(v).all() for v in methods.values()):
        raise ValueError("Incomplete receiving row registry")
    native = stage / "phenopop/forecasts.npz"
    coverage = stage / "phenopop/coverage.json"
    extra = {}
    with np.load(native) as z:
        native_ids = z["group_id"].astype(str)
        ni = {v: i for i, v in enumerate(native_ids)}
        if (
            set(ni) != set(ids)
            or len(ni) != len(ids)
            or z["values"].shape != (len(z["names"]), len(ids))
        ):
            raise ValueError("Invalid published mixture coverage")
        order = [ni[k] for k in ids]
        for name, values in zip(z["names"].tolist(), z["values"][:, order]):
            if name in methods or name in extra or np.isinf(values).any():
                raise ValueError("Ambiguous published mixture method")
            if np.isfinite(values).all():
                methods[name] = values
            else:
                extra[name] = values
    dep.extend([native, coverage])
    lower = -np.log2(enrolled.count48.to_numpy() + 1)

    def writebank(name, field):
        labels = sorted(field)
        p = np.array([field[n] for n in labels]) if field else np.empty((0, len(ids)))
        if np.nanmax(abs(p), initial=0) > 200:
            raise ValueError("Implausible exponent in native forecast")
        corrected = np.maximum(p, lower[None, :])
        counts = np.maximum(
            0, (enrolled.count48.to_numpy() + 1) * np.exp2(corrected) - 1
        )
        file = stage / name
        stored = dict(
            group_id=ids,
            names=np.array(labels, dtype=str),
            values=corrected,
            counts=counts,
        )
        if file.exists():
            with np.load(file) as old:
                for k, v in stored.items():
                    if not np.array_equal(old[k], v, equal_nan=v.dtype.kind == "f"):
                        raise ValueError("Existing bank changed")
        else:
            np.savez_compressed(file, **stored)
        dep.append(file)
        return {
            n: int((p[j] < lower).sum())
            for j, n in enumerate(labels)
            if (p[j] < lower).any()
        }

    clips = writebank("forecasts.npz", methods)
    partial_clips = writebank("partial_methods.npz", extra)
    dep += [
        stage / "nomination.json",
        stage / "frozen_plan.md",
        stage / "model_provenance.json",
        stage / "development/groups.csv.gz",
        stage / "development/historical_physical.csv.gz",
        stage / "development/filtered_f20_archive.csv.gz",
    ]
    # The separately nominated study has an independent field and decision; its bytes must also precede disclosure.
    extra_cut = stage / "development_extension"
    dep += [
        extra_cut / name
        for name in (
            "forecasts.npz",
            "issue.json",
            "frozen_plan.md",
            "repeat_dense_growth_reliability.py",
            "repeat_dense_growth_reliability_issue.py",
            "repeat_dense_growth_reliability_score.py",
        )
    ]
    dep += sorted((stage / "features").glob("*.npz"))
    info = {
        "source_registry_sha256": digest(source / "frozen_source_registry.json"),
        "target_groups_sha256": digest(source / "target_groups.csv"),
        "forecast": "forecasts.npz",
        "partial_forecast": "partial_methods.npz",
        "nominee": choice["nominee"],
        "methods": len(methods),
        "conditional_methods": len(extra),
        "groups": len(ids),
        "physical_lower_clips": clips,
        "partial_lower_clips": partial_clips,
        "sites": [FOLDS[f] for f in RECEIVERS],
        "files": {str(p.relative_to(stage)): digest(p) for p in set(dep)},
    }
    info["files"] = dict(sorted(info["files"].items()))
    save_json(stage / "f23_joint_numeric_seal.json", info)
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("action", choices=("nominate", "seal"))
    cli.add_argument("--source", type=Path)
    a = cli.parse_args()
    o = nominate(a.stage) if a.action == "nominate" else seal(a.stage, a.source)
    print(o["nominee"])
