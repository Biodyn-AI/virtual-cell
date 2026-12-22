"""Score frozen 72-hour group-count forecasts from the physically matched released wells."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 230723
ALPHA = 0.05 / (23 * 24)
EPS = 1e-12


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def group_truth(groups, physical):
    """Only score a group if every originally issued member provides a held count."""
    if (
        physical.duplicated(["group_id", "well"]).any()
        or groups.group_id.duplicated().any()
    ):
        raise ValueError("Duplicated physical roster")
    eligible = physical[physical.eligible.eq(1)].copy()
    if (eligible.count72.dropna() < 0).any() or np.isinf(eligible.count72).any():
        raise ValueError("Invalid released nuclear count")
    obs = eligible.groupby("group_id").count72.agg(
        n_finite72="count", n_eligible="size", count72="mean"
    )
    g = groups.join(obs, on="group_id", validate="one_to_one")
    if set(obs.index) != set(g.group_id) or not np.array_equal(
        g.n_eligible, g.physical_members
    ):
        raise ValueError("Original physical roster has changed")
    g.loc[g.n_finite72.ne(g.n_eligible), "count72"] = np.nan
    g["observed_log2_change"] = np.log2((g.count72 + 1) / (g.count48 + 1))
    return g


def structure(group):
    # A plate can contain multiple doses or cell states belonging to one compound.
    frame = group.reset_index(drop=True)
    plates, pi = np.unique(frame.plate.to_numpy(str), return_inverse=True)
    drugs, di = np.unique(frame.drug.to_numpy(str), return_inverse=True)
    screens, si = np.unique(frame.acquisition.to_numpy(str), return_inverse=True)
    plate_screens = np.array([si[pi == i][0] for i in range(len(plates))])
    if not np.all(si == plate_screens[pi]):
        raise ValueError("A physical plate maps to multiple acquisitions")
    cells = np.zeros((len(plates), len(drugs)))
    np.add.at(cells, (pi, di), 1)
    return pi, di, plate_screens, cells, len(screens)


def balanced_loss(group, loss):
    pi, di, _, cells, _ = structure(group)
    drugs_per_plate = (cells > 0).sum(axis=1)
    weight = 1 / (len(cells) * drugs_per_plate[pi] * cells[pi, di])
    return weight @ loss


def bootstrap(group, loss, mode, draws=100000):
    pi, di, screen, cells, n_screens = structure(group)
    if mode == "exact_cultures":
        # No drug resampling in the single-rucaparib panel. All the gated populations stay together.
        by_culture = np.array(
            [
                balanced_loss(
                    group.iloc[np.flatnonzero(screen[pi] == i)], loss[screen[pi] == i]
                )
                for i in range(n_screens)
            ]
        )
        combinations = np.asarray(
            list(itertools.product(range(n_screens), repeat=n_screens))
        )
        return by_culture[combinations].mean(axis=1)
    if mode != "crossed":
        raise ValueError("Unknown resampling unit")
    rng = np.random.default_rng(SEED)
    n_drugs = cells.shape[1]
    result = np.empty((draws, loss.shape[1]))
    for start in range(0, draws, 256):
        length = min(256, draws - start)
        drug_w = rng.multinomial(n_drugs, np.full(n_drugs, 1 / n_drugs), length)
        screen_w = rng.multinomial(n_screens, np.full(n_screens, 1 / n_screens), length)
        present = drug_w @ (cells > 0).T
        plate_w = screen_w[:, screen] * (present > 0)
        plate_sum = plate_w.sum(axis=1)
        if (plate_sum == 0).any():
            raise ValueError("Unsupported empty crossed bootstrap draw")
        plate_w = plate_w / plate_sum[:, None] / np.maximum(present, 1)
        case_w = plate_w[:, pi] * drug_w[:, di] / cells[pi, di]
        result[start : start + length] = case_w @ loss
    return result


def gain_interval(deltas):
    limits = np.quantile(deltas, [ALPHA, 0.025, 0.975], axis=0)
    return {
        "lower_family": float(limits[0]),
        "lower95": float(limits[1]),
        "upper95": float(limits[2]),
    }


def evaluate(group, p, names, nominee, mode=None):
    """Inputs align by group × model. Conditional methods compete on every site they cover."""
    available = np.isfinite(p).all(axis=0)
    if not available[names.index(nominee)]:
        raise ValueError("Nominee incomplete")
    given = p[:, available]
    field = np.asarray(names)[available].tolist()
    j = field.index(nominee)
    truth = group.observed_log2_change.to_numpy()
    loss = np.abs(given - truth[:, None])
    counts = np.maximum(0, (group.count48.to_numpy()[:, None] + 1) * np.exp2(given) - 1)
    count_loss = abs(counts - group.count72.to_numpy()[:, None])
    result = {
        "groups": len(group),
        "plates": group.plate.nunique(),
        "acquisitions": group.acquisition.nunique(),
        "drugs": group.drug.nunique(),
        "methods": len(field),
    }
    distinct = np.any(np.abs(given - given[:, j : j + 1]) > EPS, axis=0)
    other = np.arange(len(field)) != j
    result["identical_competitors"] = [
        field[i] for i in np.flatnonzero(other & ~distinct)
    ]
    both_losses = np.concatenate([loss, count_loss], axis=1)
    means = balanced_loss(group, both_losses)
    all_draws = bootstrap(group, both_losses, mode) if mode else None
    for target, offset in (("log2", 0), ("absolute_count", len(field))):
        score = means[offset : offset + len(field)]
        ranked = np.argsort(score, kind="stable")
        rivals = ranked[distinct[ranked]]
        best = int(rivals[0]) if len(rivals) else None
        entry = {
            "nominee_mae": float(score[j]),
            "rank": int(1 + np.sum(score < score[j] - EPS)),
            "strongest_distinct": field[best] if best is not None else None,
            "best_distinct_mae": float(score[best]) if best is not None else None,
            "ranking": [
                {
                    "method": field[i],
                    "mae": float(score[i]),
                    "gain_for_nominee": float(score[i] - score[j]),
                }
                for i in ranked
            ],
        }
        if mode:
            draws = all_draws[:, offset : offset + len(field)]
            delta = draws - draws[:, j : j + 1]
            entry["draws"] = len(draws)
            entry["all_rivals_reselected"] = gain_interval(delta[:, other].min(axis=1))
            if best is not None:
                entry["distinct_rivals_reselected"] = gain_interval(
                    delta[:, distinct].min(axis=1)
                )
            entry["paired_per_method"] = {
                n: dict(zip(("lower_family", "lower95", "upper95"), map(float, q)))
                for n, q in zip(
                    field, np.quantile(delta, [ALPHA, 0.025, 0.975], axis=0).T
                )
            }
        result[target] = entry
    partial = {}
    for i in np.flatnonzero(~available):
        ok = np.isfinite(p[:, i])
        entry = {"groups": int(ok.sum()), "total": len(ok)}
        if ok.any():
            sub = group.iloc[np.flatnonzero(ok)]
            q = balanced_loss(
                sub, np.column_stack([loss[ok], abs(p[ok, i] - truth[ok])])
            )
            k = int(np.argmin(q[:-1]))
            entry.update(
                native_mae=float(q[-1]),
                nominee_mae=float(q[j]),
                strongest_full=field[k],
                strongest_full_mae=float(q[k]),
            )
        partial[names[i]] = entry
    result["partial"] = partial
    return result


def score(stage, source):
    disclosure = json.loads((source / "f23_physical_release.json").read_text())
    cutoff = stage / "f23_joint_numeric_seal.json"
    seal = json.loads(cutoff.read_text())
    late = source / "late_nuclear_counts.csv"
    if (
        sha(cutoff) != disclosure["joint_forecast_sha256"]
        or sha(late) != disclosure["late_physical_sha256"]
        or sha(source / "frozen_source_registry.json")
        != disclosure["source_registry_sha256"]
        or sha(source / "target_groups.csv") != seal["target_groups_sha256"]
    ):
        raise ValueError("Invalid release or original measurement")
    read = dict(keep_default_na=False, na_values=[""])
    g = group_truth(
        pd.read_csv(source / "target_groups.csv", **read), pd.read_csv(late, **read)
    )
    names, values = [], []
    for field in (seal["forecast"], seal["partial_forecast"]):
        path = stage / field
        if sha(path) != seal["files"][field]:
            raise ValueError("Forecast hash mismatch")
        with np.load(path) as bank:
            if not np.array_equal(g.group_id, bank["group_id"]):
                raise ValueError("Group registry order mismatch")
            names.extend(bank["names"].tolist())
            values.append(bank["values"])
    p = np.vstack(values).T
    if len(set(names)) != len(names):
        raise ValueError("Duplicate method")
    primary = {}
    secondary = {}
    for (site, role), part in g[g.count72.notna()].groupby(["site", "role"], sort=True):
        if role == "primary":
            mode = "exact_cultures" if site == "London-PARP" else "crossed"
            primary[site] = evaluate(part, p[part.index], names, seal["nominee"], mode)
            for acq, subgroup in part.groupby("acquisition", sort=True):
                secondary[f"{site}/only/{acq}"] = evaluate(
                    subgroup, p[subgroup.index], names, seal["nominee"]
                )
                retained = part[part.acquisition.ne(acq)]
                if len(retained):
                    secondary[f"{site}/omit/{acq}"] = evaluate(
                        retained, p[retained.index], names, seal["nominee"]
                    )
        else:
            secondary[f"{site}/{role}"] = evaluate(
                part, p[part.index], names, seal["nominee"]
            )
    g.to_csv(
        stage / "physical_group_truth.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    result = {
        "family": 23,
        "nominee": seal["nominee"],
        "joint_forecast_sha256": sha(cutoff),
        "source_release_sha256": sha(source / "f23_physical_release.json"),
        "log2_superiority_in_both": len(primary) == 2
        and all(
            r["log2"]["all_rivals_reselected"]["lower_family"] > 0
            for r in primary.values()
        ),
        "distinct_trajectory_advantage_in_both": len(primary) == 2
        and all(
            r["log2"].get("distinct_rivals_reselected", {}).get("lower_family", 0) > 0
            for r in primary.values()
        ),
        "seed": SEED,
        "alpha": ALPHA,
        "groups_issued": len(g),
        "groups_observed": int(g.count72.notna().sum()),
        "incomplete": g.loc[
            g.count72.isna(), ["group_id", "physical_members", "n_finite72"]
        ].to_dict("records"),
        "primary": primary,
        "secondary": secondary,
    }
    (stage / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    verdict = score(args.stage, args.source)
    print(verdict["nominee"], verdict["log2_superiority_in_both"])
