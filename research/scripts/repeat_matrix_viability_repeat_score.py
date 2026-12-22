"""Measure registered predictions against one independently barcoded Sanger repeat."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_matrix_data import file_digest
from repeat_matrix_score import draw_scores, pair_weights
from repeat_matrix_viability import NOMINEE
from repeat_matrix_viability_data import NEIGHBORS, sanger_observed
from repeat_matrix_viability_score import collect


def verify_release(root):
    path = root / "release.json"
    if not path.exists():
        raise ValueError("Both laboratories must release their forecast banks first")
    receipt = json.loads(path.read_text())
    if set(receipt["sites"]) != {"Sanger", "Helsinki"} or receipt["nominee"] != NOMINEE:
        raise ValueError("Incorrect joint release")
    for filename, digest in receipt["sha256"].items():
        if file_digest(root / filename) != digest:
            raise ValueError(f"Released file changed: {filename}")


def experiment(rows, same_project=True):
    """Select the physically registered first well even if its response is unavailable."""
    if same_project:
        rows = rows[rows.same_project]
    rows = rows.sort_values(
        ["id", "same_project", "priority"], ascending=[True, False, True]
    )
    selected = rows.drop_duplicates("id").copy()
    medians = rows.groupby("id").viability.median()
    selected["median_all"] = selected.id.map(medians)
    return selected


def acquisition_components(target_plates, repeat_plates):
    """Keep every physically linked target–repeat measurement in one bootstrap unit."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    plates, inverse = np.unique(
        np.concatenate([target_plates, repeat_plates]), return_inverse=True
    )
    targets, references = np.split(inverse, 2)
    graph = coo_matrix(
        (np.ones(len(targets)), (targets, references)),
        shape=(len(plates), len(plates)),
    )
    _, labels = connected_components(graph, directed=False)
    return labels[targets]


def observations(matrix, root):
    wells = pd.read_csv(root / "repeat_metadata.csv.gz")
    roster = pd.read_csv(root / "Sanger_roster.csv.gz")
    archive = matrix / "sanger_metadata/matrix_well_stats_GDSC_007_010_plus_Spiper1.zip"
    all_values = []
    with zipfile.ZipFile(archive) as source:
        for name, group in wells.groupby("source", sort=False):
            pointers = set(group.record)
            registered = roster[roster.source == name]
            if pointers & set(
                registered[[*NEIGHBORS, "center_row"]].to_numpy().ravel()
            ):
                raise ValueError(
                    "Physical repeat overlaps registered input, anchor or target"
                )
            with source.open(name) as stream:
                raw = sanger_observed(stream, pointers)
            block = group.copy()
            block["viability"] = 100 * (1 - group.record.map(raw.inhibition))
            all_values.append(block)
    observed = pd.concat(all_values, ignore_index=True)
    physical = roster[["id", "pair", "plate", "line", "anchor"]]
    observed = observed.merge(physical, on="id", how="left", validate="m:1")
    if (
        observed.anchor.isna().any()
        or observed.anchor.any()
        or (observed.plate == observed.repeat_plate).any()
    ):
        raise ValueError("Reference must measure an issued query on a distinct plate")
    return observed


def compare(cases, bank, ids, y, draws):
    cases = cases.set_index("id").reindex(ids)
    repeat = cases.viability.to_numpy()
    paired = np.isfinite(repeat) & np.isfinite(y)
    # Define physical links from all preselected plates, before exclusion for convergence.
    assigned = cases.repeat_plate.notna()
    cases.loc[assigned, "physical_component"] = acquisition_components(
        cases.loc[assigned, "plate"], cases.loc[assigned, "repeat_plate"]
    )
    names = list(bank)
    predicted = np.column_stack(list(bank.values()))

    def summary(mask, use):
        if not mask.any():
            return {"scored": 0}
        local = cases[mask]
        truth = y[mask]
        pair = local.pair.to_numpy()
        weights = pair_weights(pair)
        source_loss = np.abs(repeat[mask] - truth)
        local_names = [k for k, keep in zip(names, use) if keep]
        model_loss = np.abs(predicted[mask][:, use] - truth[:, None])
        # Sign is improvement versus repeating the original measurement on a separate plate.
        gains = (source_loss[:, None] - model_loss).astype("float32")
        groups = [local.line, local.plate, local.repeat_plate]
        boot = draw_scores(gains, pair, groups, draws)
        intervals = np.quantile(boot, [0.025, 0.975], axis=0)
        mae = np.average(model_loss, axis=0, weights=weights)
        ref_mae = float(np.average(source_loss, weights=weights))
        nominee = local_names.index(NOMINEE)
        rivals = np.arange(len(local_names)) != nominee

        # The extra physical measurement has zero gain against itself on every draw.
        def reselected_interval(draws_by_method):
            competing_gain = np.zeros(len(draws_by_method))
            if rivals.any():
                competing_gain = np.maximum(0, draws_by_method[:, rivals].max(1))
            joint = draws_by_method[:, nominee] - competing_gain
            return np.quantile(joint, [0.025, 0.975]).tolist()

        link_boot = draw_scores(
            gains, pair, [local.line, local.physical_component], draws
        )
        strongest = min(ref_mae, float(mae[rivals].min())) if rivals.any() else ref_mae
        return {
            "scored": len(local),
            "pairs": local.pair.nunique(),
            "lines": local.line.nunique(),
            "target_plates": local.plate.nunique(),
            "reference_plates": local.repeat_plate.nunique(),
            "experimental_repeat_mae": ref_mae,
            "nominee_gain_over_strongest_including_experimental_repeat": strongest
            - float(mae[nominee]),
            "reselected_rival_including_experimental_repeat_crossed95": reselected_interval(
                boot
            ),
            "shared_physical_acquisition_sensitivity": {
                "components": int(local.physical_component.nunique()),
                "largest_component_scored_cases": int(
                    local.physical_component.value_counts().max()
                ),
                "crossed95": reselected_interval(link_boot),
                "valid_draws": len(link_boot),
            },
            "median_all_experimental_repeats_mae": float(
                np.average(abs(local.median_all - truth), weights=weights)
            ),
            "procedures": len(mae),
            "draws": draws,
            "valid_draws": len(boot),
            "nominee_rank": int(
                (mae < mae[local_names.index(NOMINEE)] - 1e-10).sum() + 1
            ),
            "best_descriptive": local_names[np.argmin(mae)],
            "methods": {
                n: {
                    "mae": float(mae[i]),
                    "gain_over_experimental_repeat": ref_mae - float(mae[i]),
                    "crossed95": intervals[:, i].tolist(),
                }
                for i, n in enumerate(local_names)
            },
        }

    all_ok = paired & np.isfinite(predicted).all(1)
    fully_covered = np.isfinite(predicted[paired]).all(0)
    report = {
        "nominated_physical_repeats": len(cases.dropna(subset=["repeat_plate"])),
        "finite_repeats_with_finite_target": int(paired.sum()),
        "all_methods": summary(all_ok, np.ones(len(names), dtype=bool)),
        "full_coverage_methods": summary(paired, fully_covered),
    }
    for key, excluded in (
        ("original_field", ("published_surface/", "published_rescue/")),
        ("expanded_field_before_rescue", ("published_rescue/",)),
        ("expanded_field_with_rescued_surfaces", ("published_surface/",)),
    ):
        included = np.array([not method.startswith(excluded) for method in names])
        report[key] = summary(
            paired & np.isfinite(predicted[:, included]).all(1), included
        )
    return report


def score(matrix, root, draws):
    verify_release(root)
    ids, bank, _ = collect(root, "Sanger")
    with np.load(root / "Sanger_truth.npz") as measured:
        lookup = dict(zip(measured["ids"], measured["y"]))
        y = np.array([lookup[i] for i in ids])
    observed = observations(matrix, root)
    same = experiment(observed)
    reported = {
        "single_per_query": "Same project first, then lowest precomputed physical-well SHA-256",
        "source_rows": len(observed.drop_duplicates(["source", "record"])),
        "forecast_release_sha256": file_digest(root / "release.json"),
        "metadata_sha256": file_digest(root / "repeat_metadata.csv.gz"),
        "matched_same_project": compare(same, bank, ids, y, draws),
    }
    if observed.same_project.all():
        reported["all_projects"] = (
            "Identical reference wells to the same-project analysis."
        )
    else:
        reported["all_projects"] = compare(
            experiment(observed, False), bank, ids, y, draws
        )
    return reported


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("matrix", type=Path)
    cli.add_argument("viability", type=Path)
    cli.add_argument("--draws", type=int, default=6000)
    args = cli.parse_args()
    out = args.viability / "repeat_scores.json"
    out.write_text(
        json.dumps(
            score(args.matrix, args.viability, args.draws), indent=2, allow_nan=False
        )
        + "\n"
    )
