"""Seal every external viability forecast and compare it with the reselected best rival."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_matrix_analog_score import save_immutable
from repeat_matrix_data import file_digest
from repeat_matrix_monotherapy_score import ablations, blends
from repeat_matrix_score import draw_scores, pair_weights
from repeat_matrix_viability import NOMINEE, TASKS, split

SITES = ("Sanger", "Helsinki")
TAIL = 0.05 / (15 * 16)


def blend(bank):
    return {**blends(bank), **ablations(bank)}


def collect(root, site):
    with np.load(root / f"{site}_inputs.npz") as z:
        _, _, anchors, _, ids = split(z)
    bank, paths = {}, [
        root / f"{site}_{suffix}"
        for suffix in (
            "inputs.npz",
            "roster.csv.gz",
            "registry.json",
            "masked_receipt.json",
        )
    ]
    for task in (*TASKS, "decrease", "parametric", "parametric_rescue"):
        f = root / "banks" / f"{site}_{task}.npz"
        with np.load(f) as z:
            names = z["names"].tolist()
            v = z["values"]
            if (
                not np.array_equal(ids, z["ids"])
                or not np.array_equal(anchors, z["anchors"])
                or len(set(names)) != len(names)
                or not set(names).isdisjoint(bank)
                or v.shape != (len(ids), len(names))
                or np.isinf(v).any()
                or (
                    task not in ("decrease", "parametric", "parametric_rescue")
                    and not np.isfinite(v).all()
                )
            ):
                raise ValueError(f"Invalid rows, columns or coverage in {f.name}")
            bank.update(zip(names, v.T))
        paths.append(f)
    bank.update(blend(bank))
    return ids, bank, paths


def seal(root):
    paths = [
        root / "frozen_plan.md",
        root / "source_scale_amendment.md",
        root / "evaluation_plan.md",
        root / "repeat_plan.md",
        root / "repeat_linkage_plan.md",
        root / "repeat_registry.json",
        root / "masked_physical_duplicates.json",
        root / "source_identity_plan.md",
        root / "repeat_metadata.csv.gz",
        root / "parametric/plan.md",
        root / "parametric/wheel.sha256",
        root / "parametric/version.json",
        root / "parametric/rescue/plan.md",
    ]
    receipts = {}
    for site in SITES:
        ids, bank, files = collect(root, site)
        paths += files
        paths.extend(
            root / sub / f"{site}_coverage.json"
            for sub in ("decrease", "parametric", "parametric/rescue")
        )
        receipts[site] = dict(
            issued=len(ids),
            methods=len(bank),
            finite={name: int(np.isfinite(v).sum()) for name, v in bank.items()},
        )
    receipt = dict(
        nominee=NOMINEE,
        sites=receipts,
        sha256={str(p.relative_to(root)): file_digest(p) for p in paths},
    )
    save_immutable(root / "release.json", receipt)
    return receipt


def assess(bank, y, meta, site, draws):
    names = list(bank)
    idx = names.index(NOMINEE)
    rivals = np.arange(len(names)) != idx
    if len(y) == 0 or not rivals.any():
        return dict(scored=len(y), reason="Insufficient complete cases or competitors")
    loss = abs(np.column_stack(list(bank.values())) - y[:, None])
    if not np.isfinite(loss).all():
        raise ValueError("Incomplete paired scoring set")
    pairs = meta["pair"]
    weights = pair_weights(pairs)
    mae = np.average(loss, axis=0, weights=weights)
    delta = (loss - loss[:, idx, None]).astype("float32")
    primary = [meta["line"], meta["plate"]] if site == "Sanger" else [meta["line"]]
    intervals = {}

    def interval(groups):
        sampled = draw_scores(delta, pairs, groups, draws)
        rival_gain = sampled[:, rivals].min(1)
        return sampled, rival_gain, np.quantile(rival_gain, [0.025, 0.975]).tolist()

    samples, rival_gain, intervals["primary"] = interval(primary)
    intervals["pair"] = interval([])[2]
    if site == "Sanger":
        intervals["pair_line_project"] = interval([meta["line"], meta["experiment"]])[2]
    ci = np.quantile(samples, [0.025, 0.975], axis=0)
    scores = {
        name: dict(
            mae=float(mae[i]), gain=float(mae[i] - mae[idx]), ci95=ci[:, i].tolist()
        )
        for i, name in enumerate(names)
    }
    best = np.flatnonzero(rivals)[np.argmin(mae[rivals])]
    return dict(
        scored=len(y),
        pairs=len(set(pairs)),
        lines=len(set(meta["line"])),
        plates=len(set(meta["plate"])) if site == "Sanger" else None,
        rank=int((mae < mae[idx] - 1e-10).sum() + 1),
        best=names[best],
        mae=float(mae[idx]),
        gain=float(mae[best] - mae[idx]),
        all_rival_intervals=intervals,
        sequence_lower=float(np.quantile(rival_gain, TAIL)),
        draws=draws,
        valid_draws=len(samples),
        scores=scores,
    )


def site_report(root, site, draws):
    ids, bank, _ = collect(root, site)
    meta = {}
    with np.load(root / f"{site}_inputs.npz") as z:
        take = ~z["anchor"] & np.isfinite(z["x"]).all(1)
        if not np.array_equal(ids, z["ids"][take]):
            raise ValueError("Prediction roster mismatch")
        meta = {
            k: z[k][take]
            for k in ("pair", "line", "plate", "experiment", "published_role")
        }
    with np.load(root / f"{site}_truth.npz") as z:
        if len(set(z["ids"])) != len(z["ids"]):
            raise ValueError("Repeated truth row")
        truth = dict(zip(z["ids"], z["y"]))
        y = np.array([truth[i] for i in ids])
    all_ok = np.isfinite(np.column_stack(list(bank.values()))).all(1) & np.isfinite(y)

    def subset(mask, methods, ndraws):
        return assess(
            {k: v[mask] for k, v in methods.items()},
            y[mask],
            {k: v[mask] for k, v in meta.items()},
            site,
            ndraws,
        )

    report = subset(all_ok, bank, draws)
    if report.get("sequence_lower", -1) > 0 and draws < 30000:
        report = subset(all_ok, bank, 30000)
    for field, excluded in [
        ("original_field", ("published_surface/", "published_rescue/")),
        ("expanded_field_before_rescue", ("published_rescue/",)),
        ("expanded_field_with_rescued_surfaces", ("published_surface/",)),
    ]:
        registered = {k: v for k, v in bank.items() if not k.startswith(excluded)}
        native_ok = np.isfinite(y) & np.isfinite(
            np.column_stack(list(registered.values()))
        ).all(1)
        comparison = subset(native_ok, registered, draws)
        if comparison.get("sequence_lower", -1) > 0 and draws < 30000:
            comparison = subset(native_ok, registered, 30000)
        report[field] = comparison
    report["issued"] = len(ids)
    report["comparable_full_coverage"] = subset(
        np.isfinite(y),
        {k: v for k, v in bank.items() if np.isfinite(v[np.isfinite(y)]).all()},
        draws,
    )
    report["individual_coverage"] = {}
    for k, v in bank.items():
        use = np.isfinite(v) & np.isfinite(y)
        report["individual_coverage"][k] = dict(
            n=int(use.sum()),
            mae=(
                float(
                    np.average(
                        abs(y[use] - v[use]), weights=pair_weights(meta["pair"][use])
                    )
                )
                if use.any()
                else None
            ),
        )
        if k != NOMINEE and use.any() and (np.isfinite(y) & ~use).any():
            report["individual_coverage"][k]["paired_to_nominee"] = subset(
                use, {NOMINEE: bank[NOMINEE], k: v}, draws
            )
    if site == "Helsinki":
        for name in set(meta["published_role"]):
            report[name] = subset(
                all_ok & (meta["published_role"] == name), bank, draws
            )
    else:
        # Distinguish shared physical assay plates from multiple plates for one pair and line.
        keys = np.array(list(zip(meta["pair"], meta["line"])), dtype=str)
        repeated = np.array(
            [len(set(meta["plate"][(keys == row).all(1)])) > 1 for row in keys]
        )
        report["replicated_pair_and_line"] = subset(all_ok & repeated, bank, draws)
        report["by_project"] = {
            str(name): subset(all_ok & (meta["experiment"] == name), bank, draws)
            for name in set(meta["experiment"])
        }
    if all_ok.any():
        omissions = {}
        for key in ("pair", "line", "plate" if site == "Sanger" else "experiment"):
            labels, counts = np.unique(meta[key][all_ok], return_counts=True)
            largest = labels[np.argmax(counts)]
            mask = all_ok & (meta[key] != largest)
            omissions[key] = dict(
                removed=largest,
                size=int(max(counts)),
                analysis=subset(mask, bank, draws),
            )
        report["omit_largest"] = omissions
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["seal", "score"])
    p.add_argument("--draws", type=int, default=6000)
    a = p.parse_args()
    seal(a.root)
    if a.stage == "score":
        report = {s: site_report(a.root, s, a.draws) for s in SITES}
        (a.root / "scores.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
