"""Cross-check every sealed competitor on identical held chemicals and intact acquisition blocks."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_painting_scaffold_review import resample
from repeat_painting_study import digest, write
from repeat_painting_production_score import pattern_weights, cluster_draws


def align(archive, ids, site):
    lookup = {n: j for j, n in enumerate(archive[f"ids{site}"])}
    if (
        len(lookup) != len(archive[f"ids{site}"])
        or len(set(ids)) != len(ids)
        or set(lookup) != set(ids)
    ):
        raise ValueError("Competitors issued different targets")
    return archive[f"values{site}"][[lookup[n] for n in ids]]


def verify_manifest(folder, manifest):
    for line in (folder / manifest).read_text().splitlines():
        h, name = line.split()
        if digest(folder / name) != h:
            raise ValueError(f"Sealed file changed: {folder / name}")


def shared_targets(forecasts, truth, sites):
    """Intersect evaluable issued parents across sites before scoring a shared-panel sensitivity."""
    shared = set(truth["ids"])
    for site in sites:
        present = np.isfinite(truth[f"profile{site}"][:, :, :8]).all(2).any(0)
        shared.intersection_update(forecasts[f"ids{site}"], truth["ids"][present])
    return shared


def evaluate(folder, retrospective_spatial=False):
    root = folder.parent
    european = folder.name.startswith("euopenscreen")
    conditional = folder.name == "confirmation_d"
    crossstudy = folder.name in {"crossstudy_u2os", "crossstudy_u2os_freshdonor"}
    if retrospective_spatial and folder.name not in (
        "confirmation_a",
        "confirmation_b",
    ):
        raise ValueError("The retrospective option is for the earlier A and B cohorts")
    external = root / "alignment" / folder.name
    covariance = root / "covariance" / folder.name
    for name, h in json.loads((folder / "seal.json").read_text()).items():
        if digest(folder / name) != h:
            raise ValueError("Original forecast changed")
    ext = json.loads((external / "seal.json").read_text())
    forecast_name = "forecasts.npz" if folder.name == "nuclear" else "predictions.npz"
    if (
        digest(external / forecast_name)
        != ext.get("our_forecasts", ext.get("predictions"))
        or digest(folder / "inputs.npz") != ext["inputs"]
    ):
        raise ValueError("Independent alignment seal changed")
    verify_manifest(covariance, "forecast.sha256")
    spec = json.loads((folder / "registry.json").read_text())
    f = np.load(folder / "forecasts.npz")
    extra = np.load(external / forecast_name)
    gp = np.load(covariance / "forecasts.npz")
    t = np.load(folder / "truth.npz")
    source = np.load(folder / "inputs.npz")
    models = [("virtual", f), ("alignment", extra), ("covariance", gp)]
    spatial = root / "spatial" / folder.name
    if (
        folder.name == "confirmation_c"
        or conditional
        or european
        or crossstudy
        or retrospective_spatial
    ):
        verify_manifest(spatial, "forecast.sha256")
        models.append(("spatial", np.load(spatial / "forecasts.npz")))
    chemistry = root / (
        "euopenscreen/chemistry.csv.gz" if european else "scaffold/mapping.csv.gz"
    )
    if conditional:
        chemistry = folder / "chemistry/mapping.csv.gz"
    if crossstudy:
        chemistry = folder / "chemistry.csv.gz"
    if conditional or crossstudy:
        archive = root / "conditional" / folder.name
        verify_manifest(archive, "forecast.sha256")
        models.append(("conditional", np.load(archive / "forecasts.npz")))
    mapping = (
        pd.read_csv(chemistry, dtype=str, keep_default_na=False)
        .set_index("id")
        .scaffold
    )
    if european or crossstudy:
        replicate = folder / "replicate_aware"
        verify_manifest(replicate, "forecast.sha256")
        models.append(("replicate", np.load(replicate / "forecasts.npz")))
    lookup = {n: j for j, n in enumerate(t["ids"])}
    output = {}
    if not np.array_equal(source["ids"], t["ids"]):
        raise ValueError("Donor and receiving arrays use different chemical axes")
    shared = shared_targets(f, t, spec["receivers"]) if crossstudy else set()
    for s in spec["receivers"]:
        ids = f[f"ids{s}"]
        ix = [lookup[n] for n in ids]
        raw = t[f"profile{s}"][:, ix, :8]
        usable = np.isfinite(raw).all(2)
        ok = usable.any(0)
        raw = np.where(usable[:, :, None], raw, np.nan)[:, ok]
        y = np.nansum(raw, axis=0) / np.isfinite(raw).sum(0)
        names = []
        parts = []
        site_models = list(models)
        if european or conditional or crossstudy:
            foundation = root / "foundation" / folder.name
            verify_manifest(foundation, f"site{s}.sha256")
            site_models.append(("foundation", np.load(foundation / f"site{s}.npz")))
        for prefix, archive in site_models:
            anchors = archive[f"anchors{s}"]
            if len(set(anchors)) != len(anchors) or set(anchors) != set(
                f[f"anchors{s}"]
            ):
                raise ValueError(
                    f"{prefix} did not receive the same calibration chemistry"
                )
            names.extend(prefix + "/" + n for n in archive[f"labels{s}"])
            parts.append(align(archive, ids, s)[ok])
        preds = np.concatenate(parts, axis=1)
        project = names.index("virtual/coupled_shape")
        generic = names.index("alignment/alignment_stack")
        predictions_half = 0.5 * (preds[:, project] + preds[:, generic])
        preds = np.concatenate([preds, predictions_half[:, None, :]], axis=1)
        names.append("fixed_half_project_alignment")
        if not np.isfinite(preds).all():
            raise ValueError("Nonfinite issued estimate")
        loss = np.abs(preds - y[:, None, :]).mean(2)
        avg = loss.mean(0)
        rng = np.random.default_rng(20261206)
        # Subtract a common per-compound loss before batched float32 products.
        centered = loss - loss[:, [project]]
        receiver = pattern_weights(raw, t[f"plates{s}"])
        components = {
            "compound": resample(centered, ids[ok], [], 6000, rng),
            "receiver_plate": cluster_draws(centered, receiver, rng),
            "receiver_batch": cluster_draws(
                centered, pattern_weights(raw, t[f"batches{s}"]), rng
            ),
        }
        memberships = [receiver]
        for d in spec["donors"]:
            sub = source[f"profile{d}"][:, ix][:, ok]
            donor = pattern_weights(sub, source[f"plates{d}"])
            components[f"donor_plate_{d}"] = cluster_draws(centered, donor, rng)
            memberships.append(donor)
        if all(i in mapping.index for i in ids[ok]):
            groups = mapping.loc[ids[ok]].to_numpy()
            components["scaffold"] = resample(centered, groups, [], 6000, rng)
            components["scaffold_donor_receiver_plates"] = resample(
                centered, groups, memberships, 6000, rng
            )
        elif european or crossstudy or folder.name.startswith("confirmation"):
            raise ValueError("Missing new scaffold mapping")
        evaluations = {}
        for nominated in [
            "alignment/alignment_stack",
            "alignment/feature_specific_stack",
            "covariance/covariance_model",
            "virtual/coupled_shape",
            "spatial/tail_spatial_stack",
            "replicate/replicate_ensemble",
            "conditional/joint_spatial",
            "foundation/hybrid_spatial_stack",
            "foundation/direct_median",
        ]:
            if nominated not in names:
                continue
            who = names.index(nominated)
            alts = np.delete(np.arange(len(names)), who)
            best = alts[avg[alts].argmin()]
            stat = {}
            for group, bank in components.items():
                diff = bank[:, alts].min(1) - bank[:, who]
                stat[group] = {
                    "ci95": np.quantile(diff, [0.025, 0.975]).tolist(),
                    "ci97_5": np.quantile(diff, [0.0125, 0.9875]).tolist(),
                    "ci98_75": np.quantile(diff, [0.00625, 0.99375]).tolist(),
                    "fixed_ci95": np.quantile(
                        bank[:, best] - bank[:, who], [0.025, 0.975]
                    ).tolist(),
                }
            if (
                folder.name == "euopenscreen"
                and nominated
                in {
                    "alignment/feature_specific_stack",
                    "spatial/tail_spatial_stack",
                    "foundation/hybrid_spatial_stack",
                    "replicate/replicate_ensemble",
                }
            ) or (conditional and nominated == "conditional/joint_spatial") or (
                folder.name == "crossstudy_u2os" and nominated == "foundation/direct_median"
            ):
                k, nominations = (1, 4) if european else ((4, 1) if crossstudy else (2, 1))
                probability = 0.05 / (
                    k * (k + 1) * nominations * (len(spec["receivers"]) - 1)
                )
                joint = components["scaffold_donor_receiver_plates"]
                gaps = joint[:, alts].min(1) - joint[:, who]
                stat["prospective_sequence"] = {
                    "tail_probability": probability,
                    "lower_bound": float(np.quantile(gaps, probability)),
                    "draws": len(gaps),
                }
            evaluations[nominated] = dict(
                mae=float(avg[who]),
                best=names[best],
                best_mae=float(avg[best]),
                gain=float(avg[best] - avg[who]),
                rank=int((avg < avg[who] - 1e-12).sum() + 1),
                uncertainty=stat,
                mae_by_feature=dict(
                    zip(
                        t["features"][:8].tolist(),
                        abs(preds[:, who] - y).mean(0).tolist(),
                    )
                ),
            )
        best_all = int(avg.argmin())
        order = np.argsort(avg)
        output[str(s)] = dict(
            scored=int(ok.sum()),
            issued=len(ids),
            methods=len(names),
            calibrators=len(f[f"anchors{s}"]),
            target_plates=len(t[f"plates{s}"]),
            target_batches=len(np.unique(t[f"batches{s}"])),
            best=names[best_all],
            mae=dict(zip(names, avg.tolist())),
            evaluations=evaluations,
            leading_methods=[names[j] for j in order[:10]],
            donor_data=spec["donors"],
            new_hidden_chemical_families_note="These are chemical IDs; scaffold-level analysis is separate",
        )
        if crossstudy:
            take = np.isin(ids[ok], sorted(shared))
            if not take.any():
                raise ValueError("No complete shared parents across the two assays")
            restricted = loss[take].mean(0)
            who = names.index("foundation/direct_median")
            rivals = np.delete(np.arange(len(names)), who)
            winner = rivals[np.argmin(restricted[rivals])]
            bank = resample(centered[take], groups[take], [m[:, take] for m in memberships], 6000, rng)
            delta = bank[:, rivals].min(1) - bank[:, who]
            output[str(s)]["shared_chemicals"] = dict(
                scored=int(take.sum()),
                mae=dict(zip(names, restricted.tolist())),
                nominee_rank=int((restricted < restricted[who] - 1e-12).sum() + 1),
                closest=names[winner],
                gain=float(restricted[winner]-restricted[who]),
                ci95=np.quantile(delta, [0.025, 0.975]).tolist(),
            )
        if conditional:
            previous = pd.read_csv(
                root / "scaffold/mapping.csv.gz", dtype=str, keep_default_na=False
            )
            forbidden = set(previous.scaffold) | set(mapping.loc[f[f"anchors{s}"]])
            fresh = ~mapping.loc[ids[ok]].isin(forbidden).to_numpy()
            if fresh.any():
                restricted = loss[fresh].mean(0)
                all_groups = mapping.loc[ids[ok]].to_numpy()
                m = resample(
                    centered[fresh],
                    all_groups[fresh],
                    [v[:, fresh] for v in memberships],
                    6000,
                    rng,
                )
                who = names.index("conditional/joint_spatial")
                rivals = np.delete(np.arange(len(names)), who)
                best = rivals[restricted[rivals].argmin()]
                gap = m[:, rivals].min(1) - m[:, who]
                output[str(s)]["new_scaffolds"] = dict(
                    chemicals=int(fresh.sum()),
                    scaffolds=len(set(all_groups[fresh])),
                    mae=float(restricted[who]),
                    best=names[best],
                    best_mae=float(restricted[best]),
                    gain=float(restricted[best] - restricted[who]),
                    ci95=np.quantile(gap, [0.025, 0.975]).tolist(),
                    ci97_5=np.quantile(gap, [0.0125, 0.9875]).tolist(),
                )
        for nom, v in evaluations.items():
            print(
                s,
                nom,
                v["rank"],
                round(v["mae"], 6),
                v["best"],
                round(v["gain"], 6),
                v["uncertainty"]["receiver_plate"]["ci95"],
                flush=True,
            )
    report = (
        "retrospective_spatial_scores.json"
        if retrospective_spatial
        else "complete_scores.json"
    )
    write(folder / report, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--retrospective-spatial", action="store_true")
    args = p.parse_args()
    evaluate(args.folder, args.retrospective_spatial)
