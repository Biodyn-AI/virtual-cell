"""Audit conditional HepG2 forecasts against all same-input competitors and physical plates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_painting_production_score import pattern_weights
from repeat_painting_scaffold_review import resample


def arrays(path, ids, site, anchors=None):
    with np.load(path) as bank:
        if anchors is not None:
            calibration = pd.Index(bank[f"anchors{site}"])
            if not calibration.is_unique or set(calibration) != set(anchors):
                raise ValueError(f"{path} lacks the same calibration roster")
        ix = pd.Index(bank[f"ids{site}"])
        if not ix.is_unique or set(ids) != set(ix):
            raise ValueError(f"{path} lacks the same query roster")
        order = ix.get_indexer(ids)
        return bank[f"labels{site}"].tolist(), bank[f"values{site}"][order]


def compare(
    loss, names, who, ids, scaffolds, donor, receiver, replicates, design="replicate"
):
    center = names.index(who)
    mae = loss.mean(0)
    gains = (loss - loss[:, [center]]).astype("f4")
    alternatives = np.flatnonzero(np.arange(len(names)) != center)
    best = alternatives[np.argmin(mae[alternatives])]
    draws = 4000
    schemes = {
        "compound": (ids, []),
        "scaffold": (scaffolds, []),
        "scaffold_donor_receiver_plates": (scaffolds, [donor, receiver]),
        f"scaffold_receiver_{design}": (scaffolds, [replicates]),
    }
    uncertainty = {}
    for key, (clusters, plates) in schemes.items():
        sampled = resample(gains, clusters, plates, draws, np.random.default_rng(76380))

        def interval(v):
            q = np.quantile(v, [0.0125, 0.025, 0.975, 0.9875])
            return {"ci95": q[[1, 2]].tolist(), "ci97_5": q[[0, 3]].tolist()}

        uncertainty[key] = {
            "best_reselected": interval(sampled[:, alternatives].min(1)),
            "closest_fixed": interval(sampled[:, best]),
        }
        # Keep each fixed comparator's paired interval alongside selection-aware
        # uncertainty. One ordered numeric matrix per scheme keeps this portable.
        paired_quantiles = np.quantile(sampled, [0.0125, 0.025, 0.975, 0.9875], axis=0)
        uncertainty[key][
            "paired_quantiles_0125_025_975_9875"
        ] = paired_quantiles.T.tolist()
    return {
        "mae": float(mae[center]),
        "rank": int((mae < mae[center] - 1e-10).sum() + 1),
        "best": names[best],
        "best_mae": float(mae[best]),
        "gain": float(mae[best] - mae[center]),
        "intervals": uncertainty,
    }


def evaluate(root, suite, shared_only=False):
    location = root / suite
    crossstudy = suite.startswith("crossstudy_")
    if shared_only and not crossstudy:
        raise ValueError("Shared chemistry is defined for the two U2OS studies")
    chemistry = location if crossstudy else root / "euopenscreen"
    donor_site = 2 if crossstudy else 21
    receivers = (31, 32) if crossstudy else (22, 23, 24)
    if crossstudy:
        from repeat_painting_crossstudy_data import verified_forecasts

        receipt = json.loads((root / "crossstudy_u2os/release.json").read_text())
        if verified_forecasts(root) != receipt["sha256"]:
            raise ValueError("Cross-study forecasts changed")
    else:
        from repeat_painting_euopenscreen import verify_banks

        verify_banks(root, suite)
    with (
        np.load(location / "truth.npz") as tr,
        np.load(location / "inputs.npz") as source,
    ):
        chem = pd.read_csv(chemistry / "chemistry.csv.gz", dtype=str).set_index("id")
        registrations = {
            "virtual": location / "forecasts.npz",
            "alignment": root / "alignment" / suite / "predictions.npz",
            "covariance": root / "covariance" / suite / "forecasts.npz",
            "spatial": root / "spatial" / suite / "forecasts.npz",
            "replicate": location / "replicate_aware/forecasts.npz",
        }
        if crossstudy:
            registrations["conditional"] = (
                root / "conditional" / suite / "forecasts.npz"
            )
        shared = set(tr["ids"])
        if shared_only:
            with np.load(registrations["virtual"]) as official:
                for s in receivers:
                    present = np.isfinite(tr[f"profile{s}"][:, :, :8]).all(2).any(0)
                    shared.intersection_update(official[f"ids{s}"], tr["ids"][present])
        answer = {}
        for s in receivers:
            with np.load(registrations["virtual"]) as official:
                ids = official[f"ids{s}"]
                anchors = official[f"anchors{s}"]
            keys = []
            values = []
            registrations["foundation"] = root / "foundation" / suite / f"site{s}.npz"
            for prefix, path in registrations.items():
                kn, cv = arrays(path, ids, s, anchors)
                keys.extend(prefix + "/" + k for k in kn)
                values.append(cv)
            predicted = np.concatenate(values, axis=1)
            blend = 0.5 * (
                predicted[:, keys.index("virtual/coupled_shape")]
                + predicted[:, keys.index("alignment/alignment_stack")]
            )
            keys.append("fixed_half_project_alignment")
            predicted = np.concatenate([predicted, blend[:, None]], axis=1)
            idx = pd.Index(tr["ids"]).get_indexer(ids)
            if np.any(idx < 0) or not np.isfinite(predicted).all():
                raise ValueError("Invalid held matching")
            raw = tr[f"profile{s}"][:, idx, :8]
            available = np.isfinite(raw).all(2)
            raw = np.where(available[:, :, None], raw, np.nan)
            ok = available.any(0)
            if shared_only:
                ok &= np.isin(ids, list(shared))
            ids = ids[ok]
            raw = raw[:, ok]
            predicted = predicted[ok]
            measured = np.nansum(raw, axis=0) / np.isfinite(raw).sum(0)
            loss = np.abs(predicted.astype(float) - measured[:, None]).mean(2)
            np.savez_compressed(
                root
                / "alignment"
                / suite
                / (f"losses_shared{s}.npz" if shared_only else f"losses{s}.npz"),
                ids=ids,
                methods=np.array(keys),
                loss=loss,
            )
            group = chem.loc[ids].scaffold.to_numpy()
            source_idx = pd.Index(source["ids"]).get_indexer(ids)
            donor = pattern_weights(
                source[f"profile{donor_site}"][:, source_idx],
                source[f"plates{donor_site}"],
            )
            receiver = pattern_weights(raw, tr[f"plates{s}"])
            replicate = pattern_weights(raw, tr[f"batches{s}"])
            # R4 alone does not estimate uncertainty across technical replicates.
            replicate = replicate[replicate.sum(1) > 0]
            receiver = receiver[receiver.sum(1) > 0]
            fs = [
                k
                for k in keys
                if k.startswith("foundation/")
                and ("spatial_stack" in k or k.endswith("hybrid_uncorrected"))
            ]
            nominated = [
                "alignment/alignment_stack",
                "alignment/feature_specific_stack",
                "spatial/tail_spatial_stack",
                "replicate/replicate_ensemble",
                *fs,
            ]
            if crossstudy:
                nominated = [
                    "foundation/direct_median",
                    "foundation/residual_median",
                    "foundation/hybrid_spatial_stack",
                    "spatial/tail_spatial_stack",
                    "virtual/coupled_shape",
                    "alignment/alignment_stack",
                    "alignment/feature_specific_stack",
                    "replicate/replicate_ensemble",
                    "conditional/joint_spatial",
                ]
            methods = dict(zip(keys, loss.mean(0).tolist()))
            if len(methods) != len(keys):
                raise ValueError("Duplicate method name")
            score = {
                "queries": len(ids),
                "anchors": len(anchors),
                "methods": len(methods),
                "ordered_methods": keys,
                "mae": methods,
                "compounds_by_feature": np.isfinite(measured).sum(0).tolist(),
                "scaffolds": len(set(group)),
                "occupied_query_plates": len(receiver),
                "candidates": {
                    k: compare(
                        loss,
                        keys,
                        k,
                        ids,
                        group,
                        donor,
                        receiver,
                        replicate,
                        "library_layout" if s == 32 else "replicate",
                    )
                    for k in nominated
                },
            }
            design_name = "library_layouts" if s == 32 else "technical_repeats"
            score[design_name] = len(replicate)
            expected = location / "complete_scores.json"
            if expected.is_file() and not shared_only:
                official = json.loads(expected.read_text())[str(s)]["mae"]
                shared = set(official) & set(methods)
                if crossstudy and set(official) != set(methods):
                    raise ValueError("Independent and official competitor lists differ")
                delta = max(abs(official[k] - methods[k]) for k in shared)
                if delta > 1e-6:
                    raise ValueError("Independent MAE differs from official score")
                score.update(
                    official_methods=len(official),
                    matched_official_methods=len(shared),
                    max_score_delta=delta,
                )
            answer[str(s)] = score
    dest = (
        root
        / "alignment"
        / suite
        / ("shared_scores.json" if shared_only else "all_scores.json")
    )
    dest.write_text(json.dumps(answer, indent=2, allow_nan=False) + "\n")
    for s, k in answer.items():
        m = k["mae"]
        w = min(m, key=m.get)
        print(
            s,
            k["queries"],
            w,
            m[w],
            k["candidates"]["spatial/tail_spatial_stack"]["rank"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "suite",
        choices=[
            "euopenscreen",
            "euopenscreen_plate",
            "crossstudy_u2os",
            "crossstudy_u2os_freshdonor",
        ],
    )
    p.add_argument("--shared-only", action="store_true")
    a = p.parse_args()
    evaluate(a.root, a.suite, a.shared_only)
