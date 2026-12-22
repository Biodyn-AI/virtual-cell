"""Score the frozen external U2OS candidates with actual physical plates and study-specific designs."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_imaging_audit import close, digest, readj
from repeat_imaging_confirmation_audit import aligned_bank
from repeat_painting_eu_replicates_score import library_counts


def scored_draws(raw, pred, receiver, other):
    # A compound may occupy more than ten differently labelled Broad plates.
    # Average its measured profile for each set of plate counts before scoring.
    total = np.zeros((len(receiver), pred.shape[1]))
    den = np.zeros(len(receiver))
    for j in range(len(pred)):
        valid = np.isfinite(raw[:, j]).all(1)
        cnt = receiver[:, valid]
        n = cnt.sum(1)
        mu = np.divide(
            cnt @ raw[valid, j],
            n[:, None],
            out=np.zeros((len(n), raw.shape[-1])),
            where=n[:, None] > 0,
        )
        w = other[:, j] * n / valid.sum()
        den += w
        for start in range(0, len(n), 128):
            take = slice(start, start + 128)
            loss = np.abs(pred[j, None] - mu[take, None, :]).mean(-1)
            total[take] += w[take, None] * loss
    ok = den > 0
    return total[ok] / den[ok, None]


def physical_bootstrap(
    raw, pred, donor, donor_design, receiver_design, scaffolds, iterations=2000
):
    dm = np.isfinite(donor).all(2)
    rm = np.isfinite(raw).all(2)
    dkeep = dm.any(1)
    rkeep = rm.any(1)
    dm = dm[dkeep]
    raw = raw[rkeep]
    dp = np.asarray(donor_design)[dkeep]
    rp = np.asarray(receiver_design)[rkeep]
    assert dm.any(0).all() and np.isfinite(raw).all(2).any(0).all()
    rng = np.random.default_rng(34907)

    def multi(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=iterations).astype("f4")

    def nested(labels):
        labs = np.unique(labels)
        return library_counts(labels, labs, multi(len(labs)), rng)

    groups, ix = np.unique(scaffolds, return_inverse=True)
    chem = multi(len(pred))
    sc = multi(len(groups))[:, ix]
    dm = (dm / dm.sum(0)).astype("f4")
    return {
        "chemical_and_physical_plates": scored_draws(
            raw, pred, multi(len(rp)), chem * (multi(len(dp)) @ dm)
        ),
        "scaffold_and_nested_assay_plates": scored_draws(
            raw, pred, nested(rp), sc * (nested(dp) @ dm)
        ),
    }


def physical_reference(raw, plates, site):
    observed = np.isfinite(raw).all(2)
    included = observed.sum(0) >= 2
    order = sorted(
        range(len(plates)),
        key=lambda i: hashlib.sha256(
            ("external-u2os-body-reference-v1/" + site + "/" + str(plates[i])).encode()
        ).digest(),
    )
    first = np.asarray(order)[np.argmax(observed[order][:, included], axis=0)]
    rest = raw[:, included].copy()
    chemicals = np.arange(included.sum())
    reference = rest[first, chemicals].copy()
    rest[first, chemicals] = np.nan
    return included, reference, rest


def remeasurement(raw, pred, donor, dp, rp, scaffold, names, plates, site):
    use, reference, rest = physical_reference(raw, plates, site)
    if not use.any():
        return dict(held_with_reference=0)
    labels = [
        "foundation/direct_median",
        "replicate/replicate_ensemble",
        "physical_remeasurement",
    ]
    bank = np.concatenate(
        [pred[use][:, [names.index(k) for k in labels[:-1]]], reference[:, None]],
        axis=1,
    )
    averages = np.abs(bank - np.nanmean(rest, 0)[:, None]).mean((0, 2))
    samples = physical_bootstrap(rest, bank, donor[:, use], dp, rp, scaffold[use])
    return dict(
        held_with_reference=int(use.sum()),
        mean_absolute_error=dict(zip(labels, averages.tolist())),
        gains_over_remeasurement={
            name: dict(
                gain=float(averages[-1] - averages[j]),
                ci95={
                    key: np.quantile(x[:, -1] - x[:, j], [0.025, 0.975]).tolist()
                    for key, x in samples.items()
                },
            )
            for j, name in enumerate(labels[:-1])
        },
    )


def evaluate(raw, pred, donor, dgroups, rgroups, scaffold, names):
    target = np.nanmean(raw, 0)
    mae = np.abs(pred - target[:, None]).mean((0, 2))
    ci = physical_bootstrap(raw, pred, donor, dgroups, rgroups, scaffold)
    candidates = {}
    for name in (
        "foundation/direct_median",
        "replicate/replicate_ensemble",
        "spatial/tail_spatial_stack",
        "alignment/feature_specific_stack",
        "foundation/hybrid_spatial_stack",
    ):
        if name not in names:
            continue
        who = names.index(name)
        all_others = [j for j in range(len(names)) if j != who]
        families = {
            "all_other_methods": all_others,
            "other_families": [
                j for j in all_others if names[j].split("/")[0] != name.split("/")[0]
            ],
        }
        if name.startswith("replicate/"):
            families["same_model_mean_first"] = [
                names.index("replicate/mean_first_ensemble")
            ]
        contrasts = {}
        for label, idx in families.items():
            w = min(idx, key=lambda k: mae[k])
            intervals = {}
            for scheme, samples in ci.items():
                gain = samples[:, idx].min(1) - samples[:, who]
                intervals[scheme] = dict(
                    valid=len(gain),
                    ci95=np.quantile(gain, [0.025, 0.975]).tolist(),
                    ci97_5=np.quantile(gain, [0.0125, 0.9875]).tolist(),
                )
            contrasts[label] = dict(
                best=names[w],
                best_mae=float(mae[w]),
                gain=float(mae[w] - mae[who]),
                uncertainty=intervals,
            )
        candidates[name] = dict(
            mae=float(mae[who]),
            rank=int((mae < mae[who] - 1e-10).sum() + 1),
            comparisons=contrasts,
        )
    present = np.isfinite(raw).all(2)
    n = present.sum(0)
    return dict(
        held=len(target),
        scaffolds=len(set(scaffold)),
        methods=len(names),
        best=names[int(mae.argmin())],
        physical_readings_per_chemical={str(k): int((n == k).sum()) for k in set(n)},
        mae=dict(zip(names, mae.tolist())),
        candidates=candidates,
    )


def run(root, suite):
    location = root / suite
    release = readj(root / "crossstudy_u2os/release.json")["sha256"]
    for path, sha in release.items():
        assert digest(root / path) == sha
    official = readj(location / "complete_scores.json")
    methods = {
        "virtual": location / "forecasts.npz",
        "alignment": root / "alignment" / suite / "predictions.npz",
        "spatial": root / "spatial" / suite / "forecasts.npz",
        "covariance": root / "covariance" / suite / "forecasts.npz",
        "conditional": root / "conditional" / suite / "forecasts.npz",
        "replicate": location / "replicate_aware/forecasts.npz",
    }
    output = {}
    with (
        np.load(location / "inputs.npz") as inp,
        np.load(location / "truth.npz") as truth,
        np.load(location / "forecasts.npz") as original,
    ):
        for k in ("ids", "features", "anchor"):
            np.testing.assert_array_equal(inp[k], truth[k])
        chemistry = pd.read_csv(
            location / "chemistry.csv.gz", dtype=str, keep_default_na=False
        ).set_index("id")
        pos = pd.Index(inp["ids"])
        observed = {}
        for site in ("31", "32"):
            ids = original["ids" + site]
            ix = pos.get_indexer(ids)
            assert np.all(ix >= 0)
            raw = truth["profile" + site][:, ix, :8]
            observed[site] = set(ids[np.isfinite(raw).all(2).any(0)])
        common = observed["31"] & observed["32"]
        for site in ("31", "32"):
            ids = original["ids" + site]
            anchors = original["anchors" + site]
            ix = pos.get_indexer(ids)
            aix = pos.get_indexer(anchors)
            assert (
                np.all(aix >= 0)
                and inp["anchor"][aix].all()
                and not inp["anchor"][ix].any()
            )
            assert not np.isfinite(inp["profile" + site][:, ix]).any()
            raw = truth["profile" + site][:, ix, :8]
            present = np.isfinite(raw).all(2)
            ok = present.any(0)
            raw = np.where(present[:, :, None], raw, np.nan)[:, ok]
            held = ids[ok]
            rows = ix[ok]
            group = chemistry.loc[held].scaffold.to_numpy()
            families = {
                **methods,
                "foundation": root / "foundation" / suite / ("site" + site + ".npz"),
            }
            names = []
            banks = []
            for prefix, file in families.items():
                assert str(file.relative_to(root)) in release
                with np.load(file) as b:
                    labels, part = aligned_bank(prefix, b, site, ids, anchors, ok)
                names.extend(labels)
                banks.append(part)
            values = np.concatenate(banks, axis=1)
            half = 0.5 * (
                values[:, names.index("virtual/coupled_shape")]
                + values[:, names.index("alignment/alignment_stack")]
            )
            names.append("fixed_half_project_alignment")
            pred = np.concatenate([values, half[:, None]], axis=1)
            assert len(set(names)) == len(names) and np.isfinite(pred).all()
            dp = inp["batches2"]
            rp = (
                np.array([v.split("_")[0] for v in truth["plates" + site]])
                if site == "31"
                else inp["batches" + site]
            )
            donor = inp["profile2"][:, rows]
            unions = {}
            for label, mask in [
                ("full", np.ones(len(rows), bool)),
                ("shared_at_both_receivers", np.array([x in common for x in held])),
            ]:
                unions[label] = evaluate(
                    raw[:, mask], pred[mask], donor[:, mask], dp, rp, group[mask], names
                )
            published = official[site]["mae"]
            mine = unions["full"]["mae"]
            assert set(mine) == set(published)
            close([mine[k] for k in published], list(published.values()))
            output[site] = dict(
                issued=len(ids),
                calibrators=len(anchors),
                held=len(held),
                physical_receiver_plates=int(present.any(1).sum()),
                receiver_designs=int(len(set(rp[present.any(1)]))),
                receiver_design_kind="library"
                if site == "31"
                else "published plate map",
                explicit_replicate_labels=sorted(set(inp["batches31"]))
                if site == "31"
                else [],
                donor_plates=int(np.isfinite(donor).all(2).any(1).sum()),
                official_all_rival_scores_reproduced=True,
                cohorts=unions,
                matched_physical_reference=remeasurement(
                    raw, pred, donor, dp, rp, group, names, truth["plates" + site], site
                ),
            )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("painting", type=Path)
    p.add_argument("suite")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(run(a.painting, a.suite), indent=2, allow_nan=False) + "\n"
    )
