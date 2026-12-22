"""Reconstruct raw JUMP confirmations and uncertainty over chemicals and physical plates."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from repeat_imaging_audit import close, digest, raw_target, readj, sealed


CANDIDATES = (
    "alignment/alignment_stack",
    "alignment/feature_specific_stack",
    "alignment/half_global_feature_stack",
    "fixed_half_project_alignment",
    "covariance/covariance_model",
    "virtual/coupled_shape",
)


def crossed_losses(raw, pred, receiver_counts, other):
    """Average replicate-weighted targets anew and keep one total weight per chemical."""
    present = np.isfinite(raw).all(2)
    patterns, membership = np.unique(present.T, axis=0, return_inverse=True)
    total = np.zeros((len(receiver_counts), pred.shape[1]))
    denominator = np.zeros(len(total))
    # Chemicals on the same set of plates can share the indices of a bootstrap
    # configuration. This gives the literal per-draw weighted average efficiently.
    for group, pattern in enumerate(patterns):
        plates = np.flatnonzero(pattern)
        if not len(plates):
            continue
        chemicals = np.flatnonzero(membership == group)
        values = raw[plates][:, chemicals]
        forecasts = pred[chemicals]
        counts = receiver_counts[:, plates]
        if len(plates) == 1:
            weights = other[:, chemicals] * counts[:, 0, None]
            errors = np.abs(forecasts - values[0, :, None]).mean(-1)
            total += weights @ errors
            denominator += weights.sum(1)
            continue
        configurations, config_index = np.unique(counts, axis=0, return_inverse=True)
        for k, frequency in enumerate(configurations):
            if frequency.sum() == 0:
                continue
            draws = np.flatnonzero(config_index == k)
            weights = other[np.ix_(draws, chemicals)] * frequency.mean()
            target = np.average(values, axis=0, weights=frequency)
            errors = np.abs(forecasts - target[:, None]).mean(-1)
            total[draws] += weights @ errors
            denominator[draws] += weights.sum(1)
    if np.any(denominator == 0):
        raise ValueError("No measured compound remains in a bootstrap draw")
    return total / denominator[:, None]


def raw_plates(folder, site, metadata, declarations, inputs, truth=None):
    """Verify every retained physical plate, including its available input measurements."""
    features = inputs["features"].tolist()
    plates = inputs["plates" + site]
    ids = inputs["ids"]
    anchor = inputs["anchor"]
    sub = metadata[
        (metadata.Metadata_Source == "source_" + site)
        & metadata.Metadata_Plate.isin(plates)
    ]
    mads = []
    physical_coords = inputs["coords" + site]
    for i, plate in enumerate(plates):
        filename = folder / "source" / f"source_{site}__{plate}.parquet"
        frame = pd.read_parquet(
            filename, columns=["Metadata_Well", *features]
        ).set_index("Metadata_Well")
        # Plate positions are the additional observations available to spatial
        # predictors. Read the actual projected wells and the public assignment.
        wells = frame.index.str.extract(r"^([A-Z]+)([0-9]+)$")
        row_numbers = [
            sum((ord(c) - 64) * 26**power for power, c in enumerate(s[::-1])) - 1
            for s in wells[0]
        ]
        xy = np.column_stack([row_numbers, wells[1].astype(int).to_numpy() - 1])
        xy = 2 * xy / xy.max(0) - 1
        labels = (
            sub[sub.Metadata_Plate == plate]
            .set_index("Metadata_Well")
            .Metadata_JCP2022.reindex(frame.index)
        )
        measured_coords = (
            pd.DataFrame(xy, index=labels).groupby(level=0).mean().reindex(ids)
        )
        close(physical_coords[i], measured_coords.to_numpy())
        vehicle = sub[
            (sub.Metadata_Plate == plate) & (sub.Metadata_JCP2022 == "JCP2022_033924")
        ].Metadata_Well
        vals = (
            frame.loc[frame.index.intersection(vehicle)]
            .replace([np.inf, -np.inf], np.nan)
            .to_numpy(float)
        )
        assert len(vals) >= 12 and np.isfinite(vals).sum(0).min() >= 8
        mads.append(
            1.4826 * np.nanmedian(np.abs(vals - np.nanmedian(vals, axis=0)), axis=0)
        )
    mads = np.array(mads)
    floor = 0.25 * np.nanmedian(np.where(mads > 0, mads, np.nan), axis=0)
    stored = inputs["profile" + site]
    if truth is not None:
        np.testing.assert_array_equal(plates, truth["plates" + site])
        np.testing.assert_array_equal(inputs["batches" + site], truth["batches" + site])
        nuclei = inputs["nuclei" + site]
        held = truth["profile" + site]
        assert (
            not np.isfinite(stored[:, ~anchor]).any()
            and not np.isfinite(held[:, anchor]).any()
        )
    for i, plate in enumerate(plates):
        actual, _, sha = raw_target(
            folder / "source", sub, site, plate, features, ids, floor
        )
        assert sha == declarations[("source_" + site, plate)]
        if truth is None:
            close(actual, stored[i])
        else:
            close(actual[anchor], stored[i, anchor])
            close(actual[~anchor], held[i, ~anchor])
            close(actual[:, 8:], nuclei[i])


def registry_check(root):
    """Count common compound IDs, source+plates and source+batches before outcome filtering."""
    panels = {}
    counts = {}
    wells = pd.read_csv(root / "source/well.csv.gz", dtype=str)
    plates = pd.read_csv(root / "source/plate.csv.gz", dtype=str)
    reference = wells.merge(
        plates[plates.Metadata_PlateType == "TARGET2"], validate="many_to_one"
    )
    excluded = set(reference.Metadata_JCP2022.dropna())
    for name in (
        "production",
        "nuclear",
        "confirmation_a",
        "confirmation_b",
        "confirmation_c",
    ):
        registry = readj(root / name / "registry.json")
        chemicals = set(registry["compounds"])
        assert len(chemicals) == len(
            registry["compounds"]
        ) and not chemicals.intersection(excluded)
        rows = registry["plates"]
        panels[name] = (
            chemicals,
            {(r["Metadata_Source"], r["Metadata_Plate"]) for r in rows},
            {(r["Metadata_Source"], r["Metadata_Batch"]) for r in rows},
        )
        counts[name] = dict(
            zip(
                ("chemical_ids", "physical_plates", "physical_batches"),
                map(len, panels[name]),
            )
        )
    comparisons = {}
    for a, b in combinations(panels, 2):
        chemicals, physical, batches = [x & y for x, y in zip(panels[a], panels[b])]
        assert not chemicals and not physical
        comparisons[a + "/" + b] = dict(
            shared_chemicals=len(chemicals),
            shared_plates=len(physical),
            shared_batches=sorted(batches),
        )
    return dict(panels=counts, excluded_TARGET2_ids=len(excluded), pairwise=comparisons)


def aligned_bank(prefix, archive, site, ids, anchors, scored):
    channel_ids = archive["ids" + site]
    positions = {v: i for i, v in enumerate(channel_ids)}
    assert set(positions) == set(ids) and len(positions) == len(channel_ids)
    np.testing.assert_array_equal(np.sort(archive["anchors" + site]), np.sort(anchors))
    labels = [prefix + "/" + n for n in archive["labels" + site]]
    values = archive["values" + site][[positions[n] for n in ids[scored]]]
    return labels, values


def method_bank(original, alignment, covariance, site, scored):
    ids = original["ids" + site]
    anchors = original["anchors" + site]
    assert len(set(ids)) == len(ids) and not set(ids).intersection(anchors)
    names = []
    parts = []
    for prefix, archive in (
        ("virtual", original),
        ("alignment", alignment),
        ("covariance", covariance),
    ):
        labels, values = aligned_bank(prefix, archive, site, ids, anchors, scored)
        names.extend(labels)
        parts.append(values)
    predicted = np.concatenate(parts, axis=1)
    half = (
        predicted[:, names.index("virtual/coupled_shape")]
        + predicted[:, names.index("alignment/alignment_stack")]
    ) / 2
    names.append("fixed_half_project_alignment")
    assert len(set(names)) == len(names) and np.isfinite(predicted).all()
    return names, np.concatenate([predicted, half[:, None]], axis=1)


def run(folder, iterations):
    root = folder.parent
    sealed(folder)
    align = root / "alignment" / folder.name
    cov = root / "covariance" / folder.name
    receipt = readj(align / "seal.json")
    assert digest(align / "predictions.npz") == receipt["our_forecasts"]
    assert digest(folder / "inputs.npz") == receipt["inputs"]
    for row in (cov / "forecast.sha256").read_text().splitlines():
        sha, name = row.split()
        assert digest(cov / name) == sha
    official = readj(folder / "complete_scores.json")
    registry = readj(folder / "registry.json")
    metadata = pd.read_csv(root / "source/well.csv.gz", dtype=str)
    manifest = readj(folder / "source/production_profiles.json")
    declarations = {
        (r["Metadata_Source"], r["Metadata_Plate"]): r["sha256"] for r in manifest
    }
    out = {}
    with (
        np.load(folder / "inputs.npz") as inputs,
        np.load(folder / "truth.npz") as truth,
        np.load(folder / "forecasts.npz") as original,
        np.load(align / "predictions.npz") as af,
        np.load(cov / "forecasts.npz") as cf,
    ):
        for key in ("ids", "anchor", "features"):
            np.testing.assert_array_equal(inputs[key], truth[key])
        np.testing.assert_array_equal(inputs["ids"], registry["compounds"])
        np.testing.assert_array_equal(
            inputs["anchor"],
            [
                int(
                    hashlib.sha256(
                        ("jump-shape-replication-v1/" + n).encode()
                    ).hexdigest(),
                    16,
                )
                % 3
                == 0
                for n in inputs["ids"]
            ],
        )
        for donor in registry["donors"]:
            raw_plates(folder, str(donor), metadata, declarations, inputs)
        lookup = {name: i for i, name in enumerate(truth["ids"])}
        for site in map(str, registry["receivers"]):
            raw_plates(folder, site, metadata, declarations, inputs, truth)
            ids = original["ids" + site]
            ix = [lookup[n] for n in ids]
            np.testing.assert_array_equal(
                inputs["anchor"][ix], np.zeros(len(ix), dtype=bool)
            )
            assert inputs["anchor"][
                [lookup[n] for n in original["anchors" + site]]
            ].all()
            raw = truth["profile" + site][:, ix, :8]
            present = np.isfinite(raw).all(2)
            scored = present.any(0)
            raw = np.where(present[:, :, None], raw, np.nan)[:, scored]
            names, predictions = method_bank(original, af, cf, site, scored)
            candidates = list(CANDIDATES)
            if folder.name == "confirmation_c":
                spatial = root / "spatial" / folder.name
                for row in (spatial / "forecast.sha256").read_text().splitlines():
                    sha, name = row.split()
                    assert digest(spatial / name) == sha
                with np.load(spatial / "forecasts.npz") as bank:
                    labels, extra = aligned_bank(
                        "spatial", bank, site, ids, original["anchors" + site], scored
                    )
                assert np.isfinite(extra).all() and not set(labels).intersection(names)
                names.extend(labels)
                candidates.append("spatial/tail_spatial_stack")
                predictions = np.concatenate([predictions, extra], axis=1)
            target = np.nanmean(raw, 0)
            mean = np.abs(predictions - target[:, None]).mean((0, 2))
            assert set(official[site]["mae"]) | {"fixed_half_project_alignment"} == set(
                names
            )
            published = official[site]["mae"]
            close([mean[names.index(k)] for k in published], list(published.values()))
            aligned = readj(align / "scores.json")[site]
            # An independently produced archive contains all 173 methods including the specified halfway blend.
            file = align / ("matched_site" + site + ".npz")
            assert digest(file) == aligned["matched_arrays_sha256"]
            with np.load(file) as matched:
                order = {v: i for i, v in enumerate(matched["ids"])}
                assert set(order) == set(ids[scored])
                idx = [order[n] for n in ids[scored]]
                mx = [
                    ("virtual/" + name if "virtual/" + name in names else name)
                    for name in matched["methods"].tolist()
                ]
                assert set(mx) == set(names)
                close(target, matched["observed"][idx])
                # Compare every output of every frozen prediction with an independently
                # aligned archive, using small blocks to limit peak memory.
                saved = matched["predictions"]
                for first in range(0, len(names), 8):
                    cols = [mx.index(k) for k in names[first : first + 8]]
                    close(predictions[:, first : first + 8], saved[np.ix_(idx, cols)])
                del saved

            rng = np.random.default_rng(6553)
            n = len(predictions)
            other = rng.multinomial(n, np.full(n, 1 / n), size=iterations).astype("f4")
            donor_plates = {}
            for donor in registry["donors"]:
                panel = inputs[f"profile{donor}"][:, ix][:, scored]
                mask = np.isfinite(panel).all(2).astype("f4")
                if (mask.sum(0) == 0).any():
                    raise ValueError(
                        "Eligible chemical lacks a complete donor measurement"
                    )
                count = len(panel)
                weights = rng.multinomial(
                    count, np.full(count, 1 / count), size=iterations
                ).astype("f4")
                other *= weights @ (mask / mask.sum(0))
                donor_plates[str(donor)] = count
            rp = len(raw)
            receiving = rng.multinomial(
                rp, np.full(rp, 1 / rp), size=iterations
            ).astype("f4")
            sampled = crossed_losses(raw, predictions, receiving, other)
            results = {}
            # Descriptive leverage after scoring. Every chemical, including all
            # extreme measurements, remains in the originally registered score.
            magnitude = np.abs(target).mean(1)
            high = np.argsort(magnitude, kind="stable")[
                -int(np.ceil(len(target) / 100)) :
            ]
            for candidate in candidates:
                who = names.index(candidate)
                rivals = np.delete(np.arange(len(names)), who)
                best = rivals[mean[rivals].argmin()]
                gain = sampled[:, rivals].min(1) - sampled[:, who]
                candidate_errors = np.abs(predictions[:, who] - target)
                raw_gains = np.abs(predictions[:, best] - target) - candidate_errors
                results[candidate] = dict(
                    error=float(mean[who]),
                    best=names[best],
                    best_error=float(mean[best]),
                    gain=float(mean[best] - mean[who]),
                    ci95=np.quantile(gain, [0.025, 0.975]).tolist(),
                    ci97_5=np.quantile(gain, [0.0125, 0.9875]).tolist(),
                    top_one_percent_share_of_error=float(
                        candidate_errors[high].sum() / candidate_errors.sum()
                    ),
                    top_one_percent_contribution_to_mean_gain=float(
                        raw_gains[high].sum() / raw_gains.size
                    ),
                    feature_gains_against_fixed_best=dict(
                        zip(
                            map(str, truth["features"][:8]),
                            raw_gains.mean(0).tolist(),
                        )
                    ),
                )
                if candidate == "spatial/tail_spatial_stack":
                    contrasts = {
                        "previous_173_methods": [
                            j
                            for j, k in enumerate(names)
                            if not k.startswith("spatial/")
                        ],
                        "same_model_without_local_adjustment": [
                            names.index("spatial/tail_uncorrected")
                        ],
                        "spatial_model_without_tail_components": [
                            names.index("spatial/ordinary_spatial_stack")
                        ],
                    }
                    results[candidate]["secondary_contrasts"] = {}
                    for label, group in contrasts.items():
                        winner = min(group, key=lambda j: mean[j])
                        delta = sampled[:, group].min(1) - sampled[:, who]
                        results[candidate]["secondary_contrasts"][label] = dict(
                            best=names[winner],
                            gain=float(mean[winner] - mean[who]),
                            ci95=np.quantile(delta, [0.025, 0.975]).tolist(),
                            ci97_5=np.quantile(delta, [0.0125, 0.9875]).tolist(),
                        )
            out[site] = dict(
                held_compounds=n,
                issued=len(ids),
                calibrators=len(original["anchors" + site]),
                methods=len(names),
                bootstrap_draws=iterations,
                receiving_plates=rp,
                receiving_batches=len(set(truth["batches" + site])),
                donor_plates=donor_plates,
                chemicals_repeated_at_receiver=int((present.sum(0) > 1).sum()),
                top_one_percent_share_of_target_magnitude=float(
                    magnitude[high].sum() / magnitude.sum()
                ),
                results=results,
                raw_donor_and_receiver_measurements_and_scores_verified=True,
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument(
        "--registries",
        action="store_true",
        help="Audit the five registries in the parent folder",
    )
    args = parser.parse_args()
    audit = (
        registry_check(args.folder)
        if args.registries
        else run(args.folder, args.iterations)
    )
    args.output.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
