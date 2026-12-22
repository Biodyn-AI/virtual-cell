"""Reconstruct the D U2OS measurements and compare masked severity-conditioned forecasts by phenotype and chemistry."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_imaging_audit import close, digest, readj, sealed
from repeat_imaging_confirmation_audit import aligned_bank, crossed_losses, raw_plates
from repeat_painting_nuclear_study import finite_mean
from repeat_painting_conditional import concentration


def clustered(raw, pred, donor, clusters, draws=2000):
    """Resample independent structure groups and both physical assays, rebuilding held responses."""
    r = np.isfinite(raw).all(2)
    d = np.isfinite(donor).all(2)
    raw = raw[r.any(1)]
    r = r[r.any(1)]
    d = d[d.any(1)]
    assert r.any(0).all() and d.any(0).all()
    groups, lookup = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(8149)

    def multi(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=draws).astype("f4")

    donor_weights = multi(len(d)) @ (d / d.sum(0)).astype("f4")
    weights = multi(len(groups))[:, lookup] * donor_weights
    receiving = multi(len(r))
    supported = (weights * (receiving @ (r / r.sum(0)).astype("f4"))).sum(1) > 0
    return crossed_losses(raw, pred, receiving[supported], weights[supported])


def group_report(raw, pred, donor, names, scaffold):
    target = np.nanmean(raw, 0)
    means = np.abs(pred - target[:, None]).mean((0, 2))
    who = names.index("conditional/joint_spatial")
    rivals = np.delete(np.arange(len(names)), who)
    chosen = rivals[means[rivals].argmin()]
    banks = {
        "chemical_plates": clustered(raw, pred, donor, np.arange(len(pred))),
        "scaffold_plates": clustered(raw, pred, donor, scaffold),
    }
    comparisons = {
        "all_other_forecasts": rivals,
        "without_phenotype_gating": [names.index("conditional/pooled_spatial")],
        "without_spatial_calibration": [names.index("conditional/joint_uncorrected")],
        "other_method_families": [
            j for j, k in enumerate(names) if not k.startswith("conditional/")
        ],
    }

    def compare(candidate, index):
        best = min(index, key=lambda j: means[j])
        uncertainty = {}
        for scheme, samples in banks.items():
            gains = samples[:, index].min(1) - samples[:, candidate]
            uncertainty[scheme] = dict(
                valid=len(gains),
                ci95=np.quantile(gains, [0.025, 0.975]).tolist(),
                ci97_5=np.quantile(gains, [0.0125, 0.9875]).tolist(),
            )
        return dict(
            best=names[best],
            best_mae=float(means[best]),
            gain=float(means[best] - means[candidate]),
            uncertainty=uncertainty,
        )

    contrasts = {k: compare(who, index) for k, index in comparisons.items()}
    tabicl = {}
    for name in ("foundation/direct_median", "foundation/direct_mean"):
        index = names.index(name)
        opponents = np.delete(np.arange(len(names)), index)
        tabicl[name] = dict(
            mae=float(means[index]),
            rank=int((means < means[index] - 1e-10).sum() + 1),
            all_rivals=compare(index, opponents),
        )
    return dict(
        held=len(pred),
        scaffolds=len(set(scaffold)),
        mae=float(means[who]),
        best=names[chosen],
        rank=int((means < means[who] - 1e-10).sum() + 1),
        comparisons=contrasts,
        published_methods=tabicl,
    )


def read_hashes(path, file):
    for line in (path / file).read_text().splitlines():
        sha, name = line.split()
        assert digest(path / name) == sha


def audit(root):
    folder = root / "confirmation_d"
    output = folder / "independent_audit"
    registry = readj(folder / "registry.json")
    sealed(folder)
    official = readj(folder / "complete_scores.json")
    metadata = pd.read_csv(root / "source/well.csv.gz", dtype=str)
    hashes = {
        (r["Metadata_Source"], r["Metadata_Plate"]): r["sha256"]
        for r in readj(folder / "source/production_profiles.json")
    }
    methods = {
        "virtual": (folder, "forecasts.npz"),
        "alignment": (root / "alignment/confirmation_d", "predictions.npz"),
        **{
            k: (root / k / "confirmation_d", "forecasts.npz")
            for k in ("covariance", "spatial", "conditional")
        },
    }
    for k, (p, _) in methods.items():
        if k != "virtual":
            read_hashes(p, "forecast.sha256")
    previous = {}
    current_plates = {
        (k["Metadata_Source"], k["Metadata_Plate"]) for k in registry["plates"]
    }
    current_batches = {
        (k["Metadata_Source"], k["Metadata_Batch"]) for k in registry["plates"]
    }
    for name in (
        "production",
        "nuclear",
        "confirmation_a",
        "confirmation_b",
        "confirmation_c",
    ):
        old = readj(root / name / "registry.json")
        assert not set(old["compounds"]) & set(registry["compounds"])
        assert not current_plates & {
            (k["Metadata_Source"], k["Metadata_Plate"]) for k in old["plates"]
        }
        overlap = current_batches & {
            (k["Metadata_Source"], k["Metadata_Batch"]) for k in old["plates"]
        }
        previous[name] = dict(
            shared_chemical_ids=0,
            shared_source_plates=0,
            shared_source_batches=sorted(overlap),
        )
    ref = pd.read_csv(root / "source/plate.csv.gz", dtype=str)
    target2 = metadata.merge(
        ref[ref.Metadata_PlateType == "TARGET2"], validate="many_to_one"
    )
    assert not set(registry["compounds"]) & set(target2.Metadata_JCP2022.dropna())
    mapping = pd.read_csv(
        folder / "chemistry/mapping.csv.gz", keep_default_na=False
    ).set_index("id")
    historical = pd.read_csv(output / "historical_neighbors.csv.gz").set_index("id")
    report = {"historical_overlap": previous, "sites": {}}
    with (
        np.load(folder / "inputs.npz") as inp,
        np.load(folder / "truth.npz") as truth,
        np.load(folder / "forecasts.npz") as base,
    ):
        for key in ("ids", "features", "anchor"):
            np.testing.assert_array_equal(inp[key], truth[key])
        np.testing.assert_array_equal(inp["ids"], registry["compounds"])
        (d,) = map(str, registry["donors"])
        raw_plates(folder, d, metadata, hashes, inp)
        donor = inp["profile" + d]
        for s in map(str, registry["receivers"]):
            raw_plates(folder, s, metadata, hashes, inp, truth)
            ids = base["ids" + s]
            anchors = base["anchors" + s]
            pos = pd.Index(inp["ids"])
            ix = pos.get_indexer(ids)
            ai = pos.get_indexer(anchors)
            assert (
                ix.min() >= 0
                and ai.min() >= 0
                and inp["anchor"][ai].all()
                and not inp["anchor"][ix].any()
            )
            raw = truth["profile" + s][:, ix, :8]
            present = np.isfinite(raw).all(2)
            use = present.any(0)
            raw = np.where(present[:, :, None], raw, np.nan)[:, use]
            froot = root / "foundation/confirmation_d"
            read_hashes(froot, f"site{s}.sha256")
            families = {**methods, "foundation": (froot, f"site{s}.npz")}
            names = []
            parts = []
            for prefix, (path, file) in families.items():
                with np.load(path / file) as b:
                    labels, part = aligned_bank(prefix, b, s, ids, anchors, use)
                    names.extend(labels)
                    parts.append(part)
            values = np.concatenate(parts, axis=1)
            blend = 0.5 * (
                values[:, names.index("virtual/coupled_shape")]
                + values[:, names.index("alignment/alignment_stack")]
            )
            names.append("fixed_half_project_alignment")
            pred = np.concatenate([values, blend[:, None]], axis=1)
            del parts, values
            assert np.isfinite(pred).all() and len(set(names)) == len(names)
            mean = np.abs(pred - np.nanmean(raw, 0)[:, None]).mean((0, 2))
            assert set(names) == set(official[s]["mae"])
            close(mean, [official[s]["mae"][k] for k in names])
            measured = ids[use]
            indx = ix[use]
            dv = donor[:, indx]
            scaffold = mapping.loc[measured, "scaffold"].to_numpy()
            current = (
                pd.read_csv(output / ("calibration_neighbors_" + s + ".csv.gz"))
                .set_index("id")
                .loc[measured]
            )
            history = historical.loc[measured]
            known = (
                (scaffold != "[unknown]")
                & current.max_tanimoto.notna().to_numpy()
                & history.max_tanimoto.notna().to_numpy()
            )
            fit = np.zeros(len(pos), bool)
            fit[ai] = True
            magnitude, _ = concentration(
                finite_mean(donor), finite_mean(inp["nuclei" + s]), fit
            )
            cutoff = float(np.quantile(magnitude[ai], 0.8))
            groups = {
                "full": np.ones(len(measured), bool),
                "known_input_magnitude_above_calibration_80th_percentile": magnitude[
                    indx
                ]
                > cutoff,
                "known_input_magnitude_below_calibration_80th_percentile": magnitude[
                    indx
                ]
                <= cutoff,
                "unseen_core_against_calibrators_and_history": known
                & ~current.matched_scaffold.to_numpy()
                & ~history.matched_scaffold.to_numpy(),
                "similarity_below_0.7_to_calibrators_and_history": known
                & (current.max_tanimoto.to_numpy() < 0.7)
                & (history.max_tanimoto.to_numpy() < 0.7),
            }
            entries = {
                k: group_report(raw[:, g], pred[g], dv[:, g], names, scaffold[g])
                if g.sum() >= 20
                else dict(held=int(g.sum()), insufficient_support=True)
                for k, g in groups.items()
            }
            report["sites"][s] = dict(
                methods=len(names),
                issued=len(ids),
                calibrators=len(anchors),
                nominal_calibrators=int(inp["anchor"].sum()),
                issued_without_scored_target=ids[~use].tolist(),
                verified_held_structures=int(known.sum()),
                unresolved_held_chemical_ids=dict(
                    zip(
                        measured[~known],
                        mapping.loc[measured[~known], "status"].tolist(),
                    )
                ),
                unmatched_before_structure_verification=int(
                    (
                        ~current.matched_scaffold.to_numpy()
                        & ~history.matched_scaffold.to_numpy()
                    ).sum()
                ),
                held=len(measured),
                receiving_plates=len(raw),
                donor_plates=len(donor),
                receiving_batches=len(set(truth["batches" + s])),
                input_magnitude_cut=cutoff,
                raw_and_official_averages_verified=True,
                groups=entries,
            )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("painting", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(audit(a.painting), indent=2, allow_nan=False) + "\n")
