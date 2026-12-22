"""Audit matched EU morphology forecasts while reconstructing targets from sampled replicate wells."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_imaging_audit import close, digest, readj, sealed
from repeat_imaging_confirmation_audit import aligned_bank, crossed_losses


def library_counts(plates, libraries, library_multiplicity, rng):
    """Sample physical technical plates conditional on a jointly selected chemical library."""
    counts = np.zeros((len(library_multiplicity), len(plates)), dtype="f4")
    for j, lib in enumerate(libraries):
        ix = np.flatnonzero(plates == lib)
        if not len(ix):
            raise ValueError(f"No physical plate for {lib}")
        for occurrences in np.unique(library_multiplicity[:, j]):
            if not occurrences:
                continue
            which = np.flatnonzero(library_multiplicity[:, j] == occurrences)
            counts[np.ix_(which, ix)] = rng.multinomial(
                len(ix) * int(occurrences),
                np.full(len(ix), 1 / len(ix)),
                size=len(which),
            )
    return counts


def draws(raw, pred, donor, dp, rp, replicates, seed=99417):
    present = np.isfinite(raw).all(2)
    donors = np.isfinite(donor).all(2)
    eligible = present.any(1)
    raw = raw[eligible]
    rp = rp[eligible]
    eligible = donors.any(1)
    donors = donors[eligible]
    dp = dp[eligible]
    p = len(raw)
    n = len(pred)
    d = len(dp)
    rng = np.random.default_rng(seed)
    chemicals = rng.multinomial(n, np.full(n, 1 / n), size=replicates).astype("f4")

    def weights(dc):
        return dc @ (donors / donors.sum(0)).astype("f4")

    def multi(k):
        return rng.multinomial(k, np.full(k, 1 / k), size=replicates).astype("f4")

    crossed = crossed_losses(raw, pred, multi(p), chemicals * weights(multi(d)))
    dl = np.array([v.rsplit("_", 2)[-2] for v in dp])
    rl = np.array([v.rsplit("_", 2)[-2] for v in rp])
    libs = np.unique(rl)
    rx = np.stack([np.isfinite(raw[rl == k]).all(2).any(0) for k in libs])
    dx = np.stack([donors[dl == k].any(0) for k in libs])
    assert np.array_equal(rx, dx) and np.all(rx.sum(0) == 1)
    groups = rx.argmax(0)
    chosen = multi(len(libs))
    dc = library_counts(dl, libs, chosen, rng)
    rc = library_counts(rl, libs, chosen, rng)
    # Both plate multiplicities include the common library draw. Divide by the
    # library multiplicity once so a library selected twice has weight two.
    count = chosen[:, groups]
    dw = np.divide(weights(dc), count, out=np.zeros_like(count), where=count > 0)
    joint = crossed_losses(raw, pred, rc, chemicals * dw)
    return dict(
        compound_donor_receiver_physical_plates=crossed,
        common_library_then_independent_physical_plates=joint,
    )


def run(root, suite, iterations):
    folder = root / suite
    registrations = {
        "virtual": (folder, "forecasts.npz"),
        "alignment": (root / "alignment" / suite, "predictions.npz"),
        "covariance": (root / "covariance" / suite, "forecasts.npz"),
        "spatial": (root / "spatial" / suite, "forecasts.npz"),
        "replicate": (folder / "replicate_aware", "forecasts.npz"),
    }
    sealed(folder)
    for name, (path, _) in registrations.items():
        if name == "virtual":
            continue
        for line in (path / "forecast.sha256").read_text().splitlines():
            sha, f = line.split()
            assert digest(path / f) == sha
    answer = {}
    with (
        np.load(folder / "truth.npz") as truth,
        np.load(folder / "inputs.npz") as inp,
        np.load(folder / "forecasts.npz") as base,
    ):
        for k in ("ids", "features", "anchor"):
            np.testing.assert_array_equal(truth[k], inp[k])
        for site in ("22", "23", "24"):
            foundation = root / "foundation" / suite
            for line in (foundation / f"site{site}.sha256").read_text().splitlines():
                sha, filename = line.split()
                assert digest(foundation / filename) == sha
            site_banks = {
                **registrations,
                "foundation": (foundation, f"site{site}.npz"),
            }
            ids = base["ids" + site]
            anchors = base["anchors" + site]
            lookup = {v: j for j, v in enumerate(truth["ids"])}
            ix = [lookup[n] for n in ids]
            assert (
                not inp["anchor"][ix].any()
                and not np.isfinite(inp["profile" + site][:, ix]).any()
            )
            assert inp["anchor"][[lookup[n] for n in anchors]].all()
            raw = truth["profile" + site][:, ix, :8]
            present = np.isfinite(raw).all(2)
            scored = present.any(0)
            raw = np.where(present[:, :, None], raw, np.nan)[:, scored]
            names = []
            banks = []
            for prefix, (path, file) in site_banks.items():
                with np.load(path / file) as z:
                    labels, part = aligned_bank(prefix, z, site, ids, anchors, scored)
                    names.extend(labels)
                    banks.append(part)
            values = np.concatenate(banks, axis=1)
            del banks
            half = (
                values[:, names.index("virtual/coupled_shape")]
                + values[:, names.index("alignment/alignment_stack")]
            ) / 2
            names.append("fixed_half_project_alignment")
            pred = np.concatenate([values, half[:, None]], axis=1)
            del values
            assert np.isfinite(pred).all() and len(set(names)) == len(names)
            target = np.nanmean(raw, 0)
            errors = np.abs(pred - target[:, None]).mean((0, 2))
            official = readj(folder / "complete_scores.json")[site]
            assert set(official["mae"]) == set(names)
            close(errors, [official["mae"][k] for k in names])
            source = inp["profile21"][:, ix][:, scored]
            ci = draws(
                raw, pred, source, inp["plates21"], truth["plates" + site], iterations
            )
            candidate = names.index("replicate/replicate_ensemble")
            choices = {
                "all_other_methods": [j for j in range(len(names)) if j != candidate],
                "other_families": [
                    j for j, x in enumerate(names) if not x.startswith("replicate/")
                ],
                "same_bank_mean_first": [names.index("replicate/mean_first_ensemble")],
                "without_local_terms": [
                    names.index("replicate/without_local_ensemble")
                ],
                "well_only": [names.index("replicate/well_only_ensemble")],
            }
            comparisons = {}
            for key, options in choices.items():
                rival = min(options, key=lambda j: errors[j])
                intervals = {}
                for scheme, loss in ci.items():
                    gap = loss[:, options].min(1) - loss[:, candidate]
                    intervals[scheme] = dict(
                        ci95=np.quantile(gap, [0.025, 0.975]).tolist(),
                        ci97_5=np.quantile(gap, [0.0125, 0.9875]).tolist(),
                    )
                comparisons[key] = dict(
                    best=names[rival],
                    mae=float(errors[rival]),
                    gain=float(errors[rival] - errors[candidate]),
                    uncertainty=intervals,
                )
            # The other original nominations remain in evidence even when
            # a different implementation from their family wins at a site.
            nominations = {}
            for name in (
                "alignment/feature_specific_stack",
                "spatial/tail_spatial_stack",
                "foundation/hybrid_spatial_stack",
            ):
                who = names.index(name)
                family = name.split("/")[0] + "/"
                nominations[name] = {}
                for label, rivals in (
                    ("all_other_methods", [j for j in range(len(names)) if j != who]),
                    (
                        "other_families",
                        [j for j, k in enumerate(names) if not k.startswith(family)],
                    ),
                ):
                    best = min(rivals, key=lambda j: errors[j])
                    bounds = {}
                    for scheme, loss in ci.items():
                        gap = loss[:, rivals].min(1) - loss[:, who]
                        bounds[scheme] = dict(
                            ci95=np.quantile(gap, [0.025, 0.975]).tolist(),
                            ci97_5=np.quantile(gap, [0.0125, 0.9875]).tolist(),
                        )
                    nominations[name][label] = dict(
                        mae=float(errors[who]),
                        best=names[best],
                        gain=float(errors[best] - errors[who]),
                        uncertainty=bounds,
                    )
            # Direct estimate of physical repeat disagreement using held wells alone.
            measures = present[:, scored].sum(0)
            repeat = []
            for j in range(len(raw)):
                use = present[j, scored] & (measures >= 2)
                if use.any():
                    others = (np.nansum(raw[:, use], 0) - raw[j, use]) / (
                        measures[use, None] - 1
                    )
                    repeat.extend(np.abs(others - raw[j, use]).mean(1))
            answer[site] = dict(
                issued=len(ids),
                held=int(scored.sum()),
                calibrators=len(anchors),
                methods=len(names),
                candidate_mae=float(errors[candidate]),
                rank=int((errors < errors[candidate] - 1e-10).sum() + 1),
                best=names[int(errors.argmin())],
                mae=dict(zip(names, errors.tolist())),
                comparisons=comparisons,
                registered_nominations=nominations,
                matched_all_official_mae=True,
                held_chemicals_by_replicate_count={
                    str(k): int((measures == k).sum()) for k in set(measures)
                },
                mean_absolute_repeat_disagreement=float(np.mean(repeat))
                if repeat
                else None,
                bootstrap_draws=iterations,
            )
    return answer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("suite", choices=["euopenscreen", "euopenscreen_plate"])
    p.add_argument("output", type=Path)
    p.add_argument("--iterations", type=int, default=2000)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(run(a.root, a.suite, a.iterations), indent=2, allow_nan=False) + "\n"
    )
