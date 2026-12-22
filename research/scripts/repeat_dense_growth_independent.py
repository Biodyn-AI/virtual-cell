"""Independently replay interphase-culture count errors using physical well pairs and shared drugs."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

CUTOFF = 0.05 / (23 * 24)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paired_growth(groups, early, late):
    early = early.loc[
        early.eligible.astype(str) == "1", ["group_id", "well", "count48"]
    ].copy()
    # A missing baseline in an unenrolled well makes pandas read the original column as text.
    early["count48"] = pd.to_numeric(early["count48"], errors="raise")
    joined = early.merge(
        late[["group_id", "well", "count72"]],
        how="left",
        on=["group_id", "well"],
        validate="one_to_one",
    )
    joined["count72"] = pd.to_numeric(joined.count72, errors="raise")
    paired = (
        joined.dropna(subset=["count72"])
        .groupby("group_id")
        .agg(
            members=("well", "size"),
            mean_early=("count48", "mean"),
            mean_late=("count72", "mean"),
        )
    )
    paired = paired.reindex(groups.group_id)
    keep = paired.members.to_numpy() == groups.physical_members.to_numpy()
    if not np.allclose(
        paired.mean_early.to_numpy()[keep], groups.count48.to_numpy()[keep]
    ):
        raise ValueError("Physical reconstruction disagrees with registered baseline")
    y = np.log2((paired.mean_late.to_numpy() + 1) / (paired.mean_early.to_numpy() + 1))
    return np.where(keep, y, np.nan)


def hierarchical_blocks(frame, errors):
    # Each block is one screen, containing a list of physical plates. Rows index drugs in a common order.
    drugs = sorted(set(frame.drug))
    code = {name: i for i, name in enumerate(drugs)}
    output = []
    for _, screen in frame.reset_index(drop=True).groupby("acquisition", sort=True):
        plates = []
        for _, plate in screen.groupby("plate", sort=True):
            block = np.zeros((len(drugs), errors.shape[1]))
            present = np.zeros(len(drugs))
            for drug, subset in plate.groupby("drug", sort=True):
                present[code[drug]] = 1
                block[code[drug]] = errors[subset.index].mean(0)
            plates.append((present, block))
        output.append(plates)
    return output


def site_loss(frame, errors):
    blocks = hierarchical_blocks(frame, errors)
    return np.mean([b.sum(0) / a.sum() for plates in blocks for a, b in plates], axis=0)


def exact_london(frame, errors):
    rows = [
        site_loss(frame.iloc[idx].reset_index(drop=True), errors[idx])
        for idx in frame.reset_index(drop=True)
        .groupby("acquisition", sort=True)
        .indices.values()
    ]
    if len(rows) != 3:
        raise ValueError("London requires three independently acquired cultures")
    return np.stack(
        [
            np.mean(np.stack(rows)[list(j)], 0)
            for j in itertools.product(range(3), repeat=3)
        ]
    )


def crossed_draws(frame, errors, draws):
    blocks = hierarchical_blocks(frame, errors)
    nd = len(blocks[0][0][0])
    ns = len(blocks)
    rng = np.random.default_rng(230723)
    for begin in range(0, draws, 256):
        n = min(256, draws - begin)
        drug = rng.multinomial(nd, np.full(nd, 1 / nd), size=n).astype(float)
        screen = rng.multinomial(ns, np.full(ns, 1 / ns), size=n)
        score = np.zeros((n, errors.shape[1]))
        available = np.zeros(n)
        for j, plates in enumerate(blocks):
            for present, block in plates:
                den = drug @ present
                ok = den > 0
                score[ok] += (drug[ok] @ block) / den[ok, None] * screen[ok, j, None]
                available[ok] += screen[ok, j]
        ok = available > 0
        if not ok.all():
            raise ValueError("No measured plates in bootstrap draw")
        yield score / available[:, None]


def sign_sensitivity(contrasts, names):
    # Treat a whole independent acquisition as one sign. An all-rival statement must
    # pass even the least favorable comparison; identical forecasts retain a p value of one.
    comparisons = {}
    for j, name in enumerate(names):
        diffs = contrasts[:, j]
        positive = int((diffs > 1e-12).sum())
        negative = int((diffs < -1e-12).sum())
        measured = positive + negative
        p = (
            sum(math.comb(measured, k) for k in range(positive, measured + 1))
            / 2**measured
        )
        comparisons[name] = {
            "positive": positive,
            "negative": negative,
            "ties": len(diffs) - measured,
            "one_sided_p": p,
        }
    return {
        "acquisitions": len(contrasts),
        "min_possible_one_sided_p": 2.0 ** (-len(contrasts)),
        "all_rivals_p": max(v["one_sided_p"] for v in comparisons.values()),
        "comparators": comparisons,
    }


def compare(frame, errors, names, candidate, uncertainty):
    point = site_loss(frame, errors)
    idx = names.index(candidate)
    rivals = np.arange(len(names)) != idx
    lowest = np.flatnonzero(rivals)[np.argmin(point[rivals])]
    output = {
        "groups": len(frame),
        "methods": len(names),
        "rank": 1 + int(np.sum(point < point[idx] - 1e-12)),
        "candidate": float(point[idx]),
        "strongest": names[lowest],
        "best": float(point[lowest]),
        "margin": float(point[lowest] - point[idx]),
        "all_mae": dict(zip(names, point.tolist())),
    }
    if uncertainty:
        units = []
        for indices in frame.groupby("acquisition", sort=True).indices.values():
            unit = site_loss(
                frame.iloc[indices].reset_index(drop=True), errors[indices]
            )
            units.append(unit[rivals] - unit[idx])
        output["acquisition_sign_test"] = sign_sensitivity(
            np.array(units), list(np.asarray(names)[rivals])
        )
        exact = frame.site.iloc[0] == "London-PARP"
        batches = (
            [exact_london(frame, errors)]
            if exact
            else crossed_draws(frame, errors, 100000)
        )
        gains = np.concatenate(
            [np.min(chunk[:, rivals], axis=1) - chunk[:, idx] for chunk in batches]
        )
        output["reselected_gain_95"] = np.quantile(gains, [0.025, 0.975]).tolist()
        output["family_lower"] = float(np.quantile(gains, CUTOFF))
        output["draws"] = len(gains)
        output["interval_method"] = (
            "exact three-culture resampling"
            if exact
            else "shared compound crossed with screen, nested plates"
        )
    return output


def run(stage, source):
    sealfile = stage / "f23_joint_numeric_seal.json"
    release = json.loads((source / "f23_physical_release.json").read_text())
    seal = json.loads(sealfile.read_text())
    latefile = source / "late_nuclear_counts.csv"
    if (
        checksum(sealfile) != release["joint_forecast_sha256"]
        or checksum(latefile) != release["late_physical_sha256"]
    ):
        raise ValueError("Forecast and registered outcomes do not match")
    groups = pd.read_csv(
        source / "target_groups.csv",
        keep_default_na=False,
        float_precision="round_trip",
    )
    early = pd.read_csv(
        source / "early_physical.csv",
        keep_default_na=False,
        float_precision="round_trip",
    )
    late = pd.read_csv(latefile, float_precision="round_trip")
    truth = paired_growth(groups, early, late)
    names = []
    matrices = []
    absolute_values = []
    for f in (seal["forecast"], "partial_methods.npz"):
        if checksum(stage / f) != seal["files"][f]:
            raise ValueError("Changed forecast bank")
        with np.load(stage / f) as z:
            if list(z["group_id"]) != groups.group_id.tolist():
                raise ValueError("Different receiving row order")
            delta = z["values"].T
            direct = z["counts"].T
            if not np.allclose(
                np.log2((direct + 1) / (groups.count48.to_numpy()[:, None] + 1)),
                delta,
                equal_nan=True,
                atol=1e-10,
            ):
                raise ValueError("Physical count and log-change forecasts disagree")
            names.extend(z["names"].tolist())
            matrices.append(delta)
            absolute_values.append(direct)
    forecast = np.concatenate(matrices, axis=1)
    if len(set(names)) != len(names):
        raise ValueError("Repeated contender")
    raw = np.concatenate(absolute_values, axis=1)
    actual = (groups.count48.to_numpy() + 1) * np.exp2(truth) - 1
    report = {}
    for site, primary in sorted(set(zip(groups.site, groups.role))):
        included = groups.site.eq(site) & groups.role.eq(primary) & np.isfinite(truth)
        f = groups.loc[included].reset_index(drop=True)
        predictions = forecast[included]
        scores = abs(predictions - truth[included, None])
        full = np.isfinite(scores).all(0)
        subsets = {"all": np.ones(len(f), bool)}
        if not full.all():
            for j in np.flatnonzero(~full):
                ok = np.isfinite(scores[:, j])
                if ok.any() and not any(
                    np.array_equal(ok, old) for old in subsets.values()
                ):
                    subsets["applicable_to_" + names[j]] = ok
        if primary == "primary":
            for acquisition in f.acquisition.unique():
                a = f.acquisition.eq(acquisition).to_numpy()
                subsets["only/" + acquisition] = a
                if (~a).any():
                    subsets["omit/" + acquisition] = ~a
        panel = {}
        for label, mask in subsets.items():
            support = np.isfinite(scores[mask]).all(0)
            panel[label] = {
                scale: compare(
                    f[mask].reset_index(drop=True),
                    field[np.ix_(mask, support)],
                    list(np.asarray(names)[support]),
                    seal["nominee"],
                    primary == "primary" and label == "all",
                )
                for scale, field in (
                    ("log2", scores),
                    ("absolute_count", abs(raw[included] - actual[included, None])),
                )
            }
        report[site + "/" + primary] = panel
    return {
        "seal_sha256": checksum(sealfile),
        "threshold": CUTOFF,
        "nominee": seal["nominee"],
        "sites": report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(args.stage, args.source), indent=2, allow_nan=False) + "\n"
    )
