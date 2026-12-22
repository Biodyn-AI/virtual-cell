"""Rescore paired frozen morphology predictions under scaffold and physical-plate clustering."""

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resample(loss, clusters, plates, n, rng):
    # Scaffolds have one multinomial weight shared by all members. A compound
    # appearing on several plates splits its weight equally among those plates.
    loss = np.asarray(loss, "f4")
    clusters = np.asarray(clusters)
    _, code = np.unique(clusters, return_inverse=True)
    size = int(code.max()) + 1
    cluster_p = np.full(size, 1 / size)
    supports = [np.asarray(z, "f4") for z in plates]
    output = []
    for start in range(0, n, 48):
        m = min(48, n - start)
        weights = rng.multinomial(size, cluster_p, size=m).astype("f4")[:, code]
        for mat in supports:
            occ = mat.sum(1) > 0
            mat = mat[occ]
            k = len(mat)
            if not k:
                raise ValueError("No occupied plate")
            weights *= rng.multinomial(k, np.full(k, 1 / k), size=m).astype("f4") @ mat
        total = weights.sum(1)
        keep = total > 0
        output.append((weights[keep] @ loss) / total[keep, None])
    return np.concatenate(output)


def resampled_observations(raw, pred, who, scaffold_weights, plate_counts):
    """Rebuild the measured target from the selected physical replicates in each draw."""
    present = np.isfinite(raw).all(2)
    patterns, ix = np.unique(present.T, axis=0, return_inverse=True)
    total = np.zeros(len(plate_counts))
    acc = np.zeros((len(plate_counts), pred.shape[1]))
    for j, pattern in enumerate(patterns):
        curves = np.flatnonzero(ix == j)
        w = plate_counts[:, pattern]
        if not pattern.any():
            continue
        ratios = w // np.maximum(np.gcd.reduce(w, axis=1), 1)[:, None]
        compositions, composition_idx = np.unique(ratios, axis=0, return_inverse=True)
        for k, r in enumerate(compositions):
            if r.sum() == 0:
                continue
            draws = np.flatnonzero(composition_idx == k)
            y = np.tensordot(r / r.sum(), raw[pattern][:, curves], axes=(0, 0))
            loss = abs(pred[curves] - y[:, None, :]).mean(2)
            wt = (
                scaffold_weights[np.ix_(draws, curves)]
                * (w[draws].sum(1) / int(pattern.sum()))[:, None]
            )
            acc[draws] += wt @ (loss - loss[:, who, None])
            total[draws] += wt.sum(1)
    good = total > 0
    return acc[good] / total[good, None]


def coverage(raw, plates):
    present = np.isfinite(raw).all(2)
    if not present.any(0).all():
        raise ValueError("A matched query has no complete physical plate")
    allocation = present / present.sum(0)
    return np.stack(
        [allocation[plates == plate].sum(0) for plate in np.unique(plates)]
    ), int((present.sum(0) > 1).sum())


def panel(root, suite, site, candidate, matched=None, expected=None):
    rawdir = root / suite
    fore = rawdir / "forecasts.npz"
    seal = json.loads((rawdir / "seal.json").read_text())
    for name in ("forecasts.npz", "inputs.npz"):
        if name in seal and sha(rawdir / name) != seal[name]:
            raise ValueError(f"Native seal mismatch: {name}")
    with np.load(fore) as native:
        anchors = native["anchors" + site]
        if (
            matched is None
            and not suite.startswith("confirmation_")
            and (root / "alignment" / suite / ("matched_site" + site + ".npz")).exists()
        ):
            matched = root / "alignment" / suite / ("matched_site" + site + ".npz")
        if matched is not None:
            summary = matched.parent / "scores.json"
            if not expected and summary.exists():
                expected = json.loads(summary.read_text())[str(site)][
                    "matched_arrays_sha256"
                ]
            if not expected or sha(matched) != expected:
                raise ValueError(
                    "Matched prediction archive must agree with recorded checksum"
                )
            with np.load(matched) as z:
                ids = z["ids"]
                pred = z["predictions"]
                given = z["observed"]
                names = z["methods"].tolist()
            if set(ids) - set(native["ids" + site]):
                raise ValueError("Matched rows outside frozen primary roster")
        else:
            ids = native["ids" + site]
            pred = native["values" + site]
            given = None
            names = native["labels" + site].tolist()
            expected = sha(fore)
    if matched is None and suite.startswith("confirmation_"):
        names = ["virtual/" + k for k in names]
        alignment = root / "alignment" / suite
        cov = root / "covariance" / suite
        amap = json.loads((alignment / "seal.json").read_text())
        cmap = {
            line.split()[1]: line.split()[0]
            for line in (cov / "forecast.sha256").read_text().splitlines()
            if line.strip()
        }
        sources = {"native": expected}
        banks = [
            ("alignment", alignment / "predictions.npz", amap["our_forecasts"]),
            ("covariance", cov / "forecasts.npz", cmap["forecasts.npz"]),
        ]
        if suite == "confirmation_c":
            spatial = root / "spatial" / suite
            checksums = {
                line.split()[1]: line.split()[0]
                for line in (spatial / "forecast.sha256").read_text().splitlines()
                if line.strip()
            }
            banks.append(("spatial", spatial / "forecasts.npz", checksums["forecasts.npz"]))
        for prefix, file, checksum in banks:
            if sha(file) != checksum:
                raise ValueError(f"{prefix} prediction digest mismatch")
            sources[prefix] = checksum
            with np.load(file) as bank:
                ext = bank["ids" + site]
                look = {v: i for i, v in enumerate(ext)}
                if (
                    len(look) != len(ext)
                    or set(ext) != set(ids)
                    or set(bank["anchors" + site]) != set(anchors)
                ):
                    raise ValueError(f"{prefix} has different queries/calibrators")
                pred = np.concatenate(
                    [pred, bank["values" + site][[look[x] for x in ids]]], axis=1
                )
                names.extend(prefix + "/" + label for label in bank["labels" + site])
        # The project/global half mixture was prespecified independently of these outcomes.
        old = names.index("virtual/coupled_shape")
        stack = names.index("alignment/alignment_stack")
        pred = np.concatenate(
            [pred, ((pred[:, old] + pred[:, stack]) / 2)[:, None]], axis=1
        )
        names.append("fixed_half_project_alignment")
        expected = hashlib.sha256(
            json.dumps(sources, sort_keys=True).encode()
        ).hexdigest()
    if len(set(ids)) != len(ids) or set(ids) & set(anchors):
        raise ValueError("Identity split invalid")
    with np.load(rawdir / "truth.npz") as z:
        lookup = {k: i for i, k in enumerate(z["ids"])}
        base = z["profile" + site]
        raw = base[:, [lookup[k] for k in ids], : pred.shape[-1]]
        flags = np.isfinite(raw).all(2)
        use = flags.any(0)
        if given is not None and not use.all():
            raise ValueError("Scored matched array contains missing observations")
        ids = ids[use]
        pred = pred[use]
        raw = raw[:, use]
        flags = np.isfinite(raw).all(2)
        actual = np.where(flags[:, :, None], raw, 0).sum(0) / flags.sum(0)[:, None]
        if given is not None:
            np.testing.assert_allclose(actual, given[use], rtol=3e-6, atol=3e-6)
        rx, repeat = coverage(raw, z["plates" + site])
    donors = {
        "production": (2, 3),
        "nuclear": (9,),
        "confirmation_a": (2,),
        "confirmation_b": (9,),
        "confirmation_c": (3,),
    }[suite]
    donor = []
    with np.load(rawdir / "inputs.npz") as z:
        allids = {k: i for i, k in enumerate(z["ids"])}
        ix = [allids[k] for k in ids]
        for d in donors:
            arr = z[f"profile{d}"][:, ix]
            donor.append(coverage(arr, z[f"plates{d}"])[0])
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite predictions")
    idx = names.index(candidate)
    duplicate = [
        i
        for i in range(len(names))
        if i != idx and np.max(np.abs(pred[:, i] - pred[:, idx])) <= 1e-7
    ]
    loss = np.abs(pred.astype(float) - actual[:, None]).mean(2)
    official = rawdir / "complete_scores.json"
    if suite.startswith("confirmation_") and official.exists():
        observed = json.loads(official.read_text())[str(site)]["mae"]
        # The original release and later expanded score file can have different
        # whole banks. Require every originally sealed method and coherent banks.
        original = {k for k in names if not k.startswith("spatial/")} - {"fixed_half_project_alignment"}
        spatial_names = {k for k in names if k.startswith("spatial/")}
        recorded = set(observed) - {"fixed_half_project_alignment"}
        if recorded not in (original, original | spatial_names):
            raise ValueError("Method roster differs from complete frozen-panel scorer")
        np.testing.assert_allclose(
            [loss[:, i].mean() for i, k in enumerate(names) if k in observed],
            [observed[k] for k in names if k in observed],
            rtol=3e-6,
            atol=2e-6,
        )
    return (
        ids,
        anchors,
        names,
        idx,
        loss,
        rx,
        donor,
        repeat,
        duplicate,
        expected,
        raw,
        pred,
    )


def compare(loss, idx, names, groups, plate, donors, count, seed, duplicate):
    stats = loss.mean(0)
    others = np.delete(np.arange(len(names)), idx)
    # Use loss differences before Float32 resampling, to retain small near ties.
    baseline = loss[:, idx, None]
    centered = loss - baseline
    all_p = [("scaffold", []), ("scaffold_receiving_plate", [plate])]
    if donors:
        all_p.append(("scaffold_all_labs_plates", [plate, *donors]))
    samples = {
        k: resample(centered, groups, plates, count, np.random.default_rng(seed + i))
        for i, (k, plates) in enumerate(all_p)
    }

    def one(mask):
        best = mask[stats[mask].argmin()]
        ci = {
            tag: np.quantile(-v[:, mask].min(1), [0.025, 0.975]).tolist()
            for tag, v in samples.items()
        }
        fixed = {
            tag: np.quantile(-v[:, best], [0.025, 0.975]).tolist()
            for tag, v in samples.items()
        }
        family_ci = {
            tag: np.quantile(-v[:, mask].min(1), [0.0125, 0.9875]).tolist()
            for tag, v in samples.items()
        }
        return {
            "best": names[best],
            "best_mae": float(stats[best]),
            "candidate_minus_best": float(stats[idx] - stats[best]),
            "best_minus_candidate_gain": float(stats[best] - stats[idx]),
            "candidate_minus_reselected_best_ci": ci,
            "candidate_minus_fixed_best_ci": fixed,
            "candidate_minus_reselected_best_ci_97.5pct": family_ci,
        }

    distinct = np.asarray([i for i in others if i not in duplicate], dtype=int)
    return {
        "compounds": len(loss),
        "scaffolds": len(set(groups)),
        "physical_receiving_plates": int((plate.sum(1) > 0).sum()),
        "candidate_mae": float(stats[idx]),
        "all_rivals": one(others),
        "individually_sealed_rivals": (
            one(
                np.array(
                    [i for i in others if names[i] != "fixed_half_project_alignment"]
                )
            )
            if "fixed_half_project_alignment" in names
            else None
        ),
        "original_173_rivals": (
            one(np.array([i for i in others if not names[i].startswith("spatial/")]))
            if any(k.startswith("spatial/") for k in names) else None
        ),
        "excluding_identical_predictions": (
            one(distinct) if len(distinct) and duplicate else None
        ),
        "valid_bootstrap_draws": {k: len(v) for k, v in samples.items()},
    }


def evaluate(root, suite, site, candidate, matched=None, expected=None, n=4000):
    from repeat_painting_scaffold_neighbors import load_chemistry, nearest, describe

    store = root / "scaffold"
    outdir = store / suite
    outdir.mkdir(exist_ok=True)
    ids, anchors, names, idx, loss, rx, donor, rep, dup, h, raw, pred = panel(
        root, suite, site, candidate, matched, expected
    )
    mapping, fp = load_chemistry(store)
    if set(ids) - mapping.keys() or set(anchors) - mapping.keys():
        raise ValueError("Unregistered compound")
    near = nearest(ids, anchors, mapping, fp)
    known = np.array([k in fp for k in ids])
    scaffold = np.array([mapping[k]["scaffold"] for k in ids])
    if not np.any(known):
        raise ValueError("No chemical identities mapped")
    similarity = np.array([r["max_tanimoto"] for r in near])
    conn = np.array([r["matched_connectivity"] for r in near])
    shared = np.array([r["matched_scaffold"] for r in near])
    neighborfile = outdir / ("neighbors_site" + site + ".csv.gz")
    temp = outdir / ("neighbors_site" + site + f".{os.getpid()}.csv.gz")
    with gzip.open(temp, "wt") as f:
        writer = csv.DictWriter(f, fieldnames=list(near[0]))
        writer.writeheader()
        writer.writerows(near)
    temp.replace(neighborfile)
    masks = {
        "all": np.ones(len(ids), bool),
        "verified_structures": known,
        "ring_scaffolds": known & (scaffold != "[acyclic]"),
        "unseen_connectivity": known & ~conn,
        "unseen_scaffold": known & ~shared,
        "similarity_below_0.8": known & (similarity < 0.8),
        "similarity_below_0.7": known & (similarity < 0.7),
    }
    history = outdir / "registry_neighbors.csv.gz"
    if history.exists():
        with gzip.open(history, "rt") as stream:
            previous = {r["id"]: r for r in csv.DictReader(stream)}
        old = np.array(
            [
                float(previous[k]["previous_production_and_nuclear_tanimoto"])
                for k in ids
            ]
        )
        masks["below_0.8_to_calibration_and_previous_studies"] = (
            known & (similarity < 0.8) & (old < 0.8)
        )
        prior_sc = np.array(
            [
                previous[k]["previous_production_and_nuclear_same_scaffold"] == "True"
                for k in ids
            ]
        )
        masks["unseen_scaffold_in_calibration_and_previous_studies"] = (
            known & ~shared & ~prior_sc
        )
        if suite == "confirmation_c":
            earlier_similarity = np.array(
                [float(previous[k]["other_confirmation_tanimoto"]) for k in ids]
            )
            earlier_scaffold = np.array(
                [previous[k]["other_confirmation_same_scaffold"] == "True" for k in ids]
            )
            masks["below_0.8_to_calibration_and_all_earlier_suites"] = (
                known & (similarity < 0.8) & (old < 0.8) & (earlier_similarity < 0.8)
            )
            masks["unseen_scaffold_in_calibration_and_all_earlier_suites"] = (
                known & ~shared & ~prior_sc & ~earlier_scaffold
            )
    reports = {}
    seen = {}
    for i, (key, mask) in enumerate(masks.items()):
        code = mask.tobytes()
        if code in seen:
            reports[key] = dict(reports[seen[code]], same_population_as=seen[code])
            continue
        if not mask.sum():
            reports[key] = {"compounds": 0}
            continue
        seen[code] = key
        reports[key] = compare(
            loss[mask],
            idx,
            names,
            scaffold[mask],
            rx[:, mask],
            [m[:, mask] for m in donor] if key == "all" else [],
            n,
            627201 + i,
            dup,
        )
    if rep:
        _, s_code = np.unique(scaffold, return_inverse=True)
        rng = np.random.default_rng(550226)
        sc_w = rng.multinomial(
            int(s_code.max()) + 1,
            np.full(int(s_code.max()) + 1, 1 / (int(s_code.max()) + 1)),
            size=n,
        )[:, s_code].astype("f4")
        plate_w = rng.multinomial(len(raw), np.full(len(raw), 1 / len(raw)), size=n)
        differences = resampled_observations(raw, pred, idx, sc_w, plate_w)
        rivals = np.delete(np.arange(len(names)), idx)
        actual_resampling = {
            "recomputed": True,
            "valid_draws": len(differences),
            "candidate_minus_reselected_best_ci": np.quantile(
                -differences[:, rivals].min(1), [0.025, 0.975]
            ).tolist(),
            "candidate_minus_reselected_best_ci_97.5pct": np.quantile(
                -differences[:, rivals].min(1), [0.0125, 0.9875]
            ).tolist(),
        }
    else:
        actual_resampling = {
            "recomputed": False,
            "reason": "Exactly one physical measurement per evaluated compound; resampling the observed mean is identical to physical-plate multiplicity resampling.",
            "candidate_minus_reselected_best_ci": reports["all"]["all_rivals"][
                "candidate_minus_reselected_best_ci"
            ]["scaffold_receiving_plate"],
            "candidate_minus_reselected_best_ci_97.5pct": reports["all"]["all_rivals"][
                "candidate_minus_reselected_best_ci_97.5pct"
            ]["scaffold_receiving_plate"],
        }
    report = {
        "suite": suite,
        "site": site,
        "candidate": candidate,
        "matched_sha256": h,
        "method_count": len(names),
        "identical_rivals": [names[i] for i in dup],
        "n_scored": len(ids),
        "calibrators": len(anchors),
        "missing_calibrator_structures": int(sum(x not in fp for x in anchors)),
        "multi_plate_measured_compounds": rep,
        "receiving_replicate_resampling": actual_resampling,
        "neighbors": describe(near),
        "subgroups": reports,
        "sign": "negative candidate_minus_best means lower candidate MAE; positive best_minus_candidate_gain means improvement",
        "estimand": "Frozen compound-mean predictions and observations. Within a compound multi-plate exposure is allocated equally to represented physical plates.",
    }
    file = outdir / ("site" + site + "_" + candidate.replace("/", "_") + ".json")
    file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        suite,
        site,
        report["neighbors"]["similarity_at_least_0.8"],
        reports["all"]["all_rivals"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("suite")
    p.add_argument("site")
    p.add_argument("--candidate", default="alignment/alignment_stack")
    p.add_argument("--matched", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--draws", type=int, default=4000)
    a = p.parse_args()
    evaluate(a.root, a.suite, a.site, a.candidate, a.matched, a.sha256, a.draws)
