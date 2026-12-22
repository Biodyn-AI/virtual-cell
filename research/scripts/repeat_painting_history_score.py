"""Release and evaluate withheld morphology against its strongest matched method per draw."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_painting_confirmation_score import align, verify_manifest
from repeat_painting_historical import physical_mean
from repeat_painting_production_score import pattern_weights
from repeat_painting_scaffold_review import resample, resampled_observations
from repeat_painting_study import digest, write

PANELS = {"historical_transfer": (7, 15), "historical_transfer_7body": (7,)}
NOMINEE = "foundation/history_residual_median"


def external_choice(scores):
    """Apply the registered two-site rule to all identically evaluated methods."""
    panels = [scores[str(site)]["scores"] for site in PANELS["historical_transfer"]]
    reference = "statistical/calibration_median"
    if set(panels[0]) != set(panels[1]) or any(
        p[reference]["mae"] <= 0 for p in panels
    ):
        raise ValueError(
            "Both primary sites need the same scored bank and a positive reference error"
        )
    ratios = {
        name: float(np.mean([p[name]["mae"] / p[reference]["mae"] for p in panels]))
        for name in panels[0]
    }
    ordered = sorted(ratios, key=lambda n: (ratios[n], n))
    return {"method": ordered[0], "runner_up": ordered[1], "normalized": ratios}


def load(folder, site, verified=True):
    directory = folder / "verified" if verified else folder
    history = "history_verified.npz" if verified else "history.npz"
    paths = {
        "inputs.npz": digest(folder / "inputs.npz"),
        "../historical_transfer/"
        + history: digest(folder.parent / "historical_transfer" / history),
    }
    names = []
    values = []
    for group in ("statistical", "spatial", "foundation", "generic", "catboost"):
        if group == "generic":
            receipt = directory / "generic/forecast.sha256"
            archive_path = directory / "generic/forecasts.npz"
        else:
            receipt = directory / f"{group}_{site}.sha256"
            archive_path = directory / f"{group}_{site}.npz"
        file = str(archive_path.relative_to(folder))
        paths[file] = digest(folder / file)
        paths[str(receipt.relative_to(folder))] = digest(receipt)
        verify_manifest(receipt.parent, receipt.name)
        with np.load(folder / file) as archive:
            these = archive[f"anchors{site}"]
            if not names:
                ids = archive[f"ids{site}"]
                anchors = these
            if len(set(these)) != len(these) or set(these) != set(anchors):
                raise ValueError(f"{group} has different physical calibrators")
            names.extend(group + "/" + k for k in archive[f"labels{site}"])
            values.append(align(archive, ids, site))
    bank = np.concatenate(values, axis=1)
    if (
        not np.isfinite(bank).all()
        or len(set(names)) != len(names)
        or NOMINEE not in names
    ):
        raise ValueError("Invalid prediction bank")
    return ids, anchors, names, bank, paths


EXTERNAL = {"historical_external": (42,), "historical_external_7body": (41, 42)}


def release(root, panels=PANELS, nomination=None):
    receipts = {}
    for panel, sites in panels.items():
        folder = root / panel
        hashes = {}
        if nomination is not None:
            hashes["../historical_transfer/external_nomination.json"] = digest(
                root / "historical_transfer/external_nomination.json"
            )
        for site in sites:
            ids, anchors, names, pred, paths = load(folder, site)
            if nomination is not None and nomination not in names:
                raise ValueError("Selected method absent at receiving site")
            hashes.update(paths)
            with np.load(folder / "inputs.npz") as inp:
                if np.isfinite(inp[f"profile{site}"][:, ~inp["anchor"]]).any():
                    raise ValueError("Held cell bodies appeared")
            print("verified", panel, site, len(ids), len(anchors), len(names))
        for filename in ("chemistry.csv.gz", "registry.json", "frozen_data_plan.md"):
            if (folder / filename).is_file():
                hashes[filename] = digest(folder / filename)
        receipts[panel] = {"sha256": hashes}
    for panel, receipt in receipts.items():
        write(root / panel / "release.json", receipt)


def evaluate(folder, site, draws=6000, nominee=NOMINEE):
    ids, anchors, names, pred, _ = load(folder, site)
    with np.load(folder / "truth.npz") as truth:
        ix = {s: i for i, s in enumerate(truth["ids"])}
        features = truth["features"][:-8].tolist()
        raw = truth[f"profile{site}"][:, [ix[k] for k in ids], : len(features)]
        plates = truth[f"plates{site}"]
        batches = truth[f"batches{site}"]
    complete = np.isfinite(raw).all(2)
    raw = np.where(complete[:, :, None], raw, np.nan)
    good = complete.any(0)
    y = physical_mean(raw[:, good])
    pred = pred[good]
    raw = raw[:, good]
    chemistry = pd.read_csv(
        folder / "chemistry.csv.gz", dtype=str, keep_default_na=False
    ).set_index("id", verify_integrity=True)
    groups = chemistry.loc[ids[good], "scaffold"].to_numpy()
    loss = abs(pred - y[:, None]).mean(2)
    avg = loss.mean(0)
    who = names.index(nominee)
    rivals = np.delete(np.arange(len(names)), who)
    centered = loss - loss[:, who, None]
    rng = np.random.default_rng(20261207)
    receiver = pattern_weights(raw, plates)
    simulations = {
        "compound": resample(centered, ids[good], [], draws, rng),
        "scaffold": resample(centered, groups, [], draws, rng),
        "scaffold_batch": resample(
            centered, groups, [pattern_weights(raw, batches)], draws, rng
        ),
        "scaffold_plate": resample(centered, groups, [receiver], draws, rng),
    }
    # Draw physical plates once for the study, resampling each parent's mean
    # readout where multiple plates survive the same draw.
    group_names, codes = np.unique(groups, return_inverse=True)
    active = np.isfinite(raw).all(2).any(1)
    raw = raw[active]
    batch = batches[active]
    nplate = len(raw)
    draws_physical = []
    for k in range(0, draws, 60):
        size = min(60, draws - k)
        sc = rng.multinomial(
            len(group_names), np.full(len(group_names), 1 / len(group_names)), size=size
        )[:, codes]
        pc = rng.multinomial(nplate, np.full(nplate, 1 / nplate), size=size)
        draws_physical.append(resampled_observations(raw, pred, who, sc, pc))
    simulations["physical_measurements"] = np.concatenate(draws_physical)
    intervals = {}
    best = int(rivals[avg[rivals].argmin()])
    for name, z in simulations.items():
        gap = z[:, rivals].min(1) - z[:, who]
        intervals[name] = dict(
            ci95=np.quantile(gap, [0.025, 0.975]).tolist(),
            ci97_5=np.quantile(gap, [0.0125, 0.9875]).tolist(),
            fixed_ci95=np.quantile(z[:, best] - z[:, who], [0.025, 0.975]).tolist(),
        )
    joint = simulations["physical_measurements"]
    each = np.quantile(joint, [0.025, 0.975], axis=0)
    family = {
        "historical_transfer": 7,
        "historical_external": 8,
        "historical_external_7body": 11,
    }.get(folder.name)
    tail = 0.05 / (family * (family + 1)) if family else 0.025
    lower = float(np.quantile(joint[:, rivals].min(1) - joint[:, who], tail))
    leave = {}
    for b in np.unique(batch):
        remaining = raw[batch != b]
        if len(remaining) == 0:
            continue
        target = physical_mean(remaining)
        keep = np.isfinite(target).all(1)
        if keep.any():
            alternative = abs(pred[keep] - target[keep, None]).mean((0, 2))
            leave[b] = float(alternative[rivals].min() - alternative[who])
    return dict(
        issued=len(ids),
        scored=int(good.sum()),
        anchors=len(anchors),
        occupied_plates=nplate,
        occupied_batches=len(np.unique(batch)),
        scaffolds=len(group_names),
        methods=len(names),
        features=features,
        nominee=nominee,
        mae=float(avg[who]),
        rank=int((avg < avg[who] - 1e-12).sum() + 1),
        best=names[best],
        best_mae=float(avg[best]),
        gain=float(avg[best] - avg[who]),
        scores={
            n: dict(mae=float(avg[i]), gap_ci95=each[:, i].tolist())
            for i, n in enumerate(names)
        },
        per_feature_mae=dict(zip(features, abs(pred[:, who] - y).mean(0).tolist())),
        uncertainty=intervals,
        tail_probability=tail if family else None,
        prospective_lower=lower if family else None,
        draws=len(joint),
        leave_batch=leave,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["release", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("--external", action="store_true")
    args = p.parse_args()
    panels = EXTERNAL if args.external else PANELS
    nominee = NOMINEE
    if args.external:
        choice = json.loads(
            (args.root / "historical_transfer/external_nomination.json").read_text()
        )
        if (
            digest(args.root / "historical_transfer/complete_scores.json")
            != choice["scores_sha256"]
        ):
            raise ValueError("Historical selection no longer matches scored inputs")
        nominee = choice["method"]
    if args.stage == "release":
        release(args.root, panels, nominee if args.external else None)
    else:
        for panel, sites in panels.items():
            f = args.root / panel
            out = {}
            for site in sites:
                row = evaluate(f, site, nominee=nominee)
                if (row["prospective_lower"] or 0) > 0:
                    row = evaluate(f, site, 30000, nominee)
                out[str(site)] = row
                print(
                    panel,
                    site,
                    row["scored"],
                    row["rank"],
                    row["gain"],
                    row["prospective_lower"],
                    flush=True,
                )
            write(f / "complete_scores.json", out)
            if panel == "historical_transfer":
                choice = external_choice(out)
                choice["scores_sha256"] = digest(f / "complete_scores.json")
                write(f / "external_nomination.json", choice)
