"""Score paired participants against the best resampled oxygen-saturation rival."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_erythrocyte_oxygen_source import digest


def participant_errors(observed, forecasts, participants):
    people, indices = np.unique(participants, return_inverse=True)
    total = np.zeros((len(people), len(forecasts)))
    np.add.at(total, indices, np.abs(forecasts - observed).T)
    return people, total / np.bincount(indices)[:, None]


def score_panel(observed, forecasts, groups, names, nomination, repetitions):
    people, errors = participant_errors(observed, forecasts, groups)
    point = errors.mean(axis=0)
    nominee = names.index(nomination)
    alias = np.max(np.abs(forecasts - forecasts[[nominee]]), axis=1) < 1e-10
    other = np.arange(len(names)) != nominee
    rivals = {"all": np.flatnonzero(other), "distinct": np.flatnonzero(other & ~alias)}
    reference_free = np.asarray([n.startswith("without_reference/") for n in names])
    literature = np.asarray(
        [n.removeprefix("without_reference/").startswith("ucl_2025/") for n in names]
    )
    if np.any(literature):
        rivals["pre_literature_field"] = np.flatnonzero(other & ~literature)
        rivals["ucl_2025"] = np.flatnonzero(literature)
    if np.any(reference_free):
        rivals["original_field"] = np.flatnonzero(other & ~reference_free & ~literature)
        rivals["fully_reference_free"] = np.flatnonzero(reference_free)
    if not len(rivals["distinct"]):
        raise ValueError("No distinguishable alternative")
    answer = {
        "rank": 1 + int(np.sum(point < point[nominee] - 1e-12)),
        "methods": len(names),
        "participants": len(people),
        "specimens": len(observed),
        "nominee_MAE": float(point[nominee]),
        "aliases": np.asarray(names)[other & alias].tolist(),
        "ranking": sorted(zip(names, point.tolist()), key=lambda z: z[1]),
    }
    named = {n for n in names if n.startswith("published/")}
    if "reference_persistence" in names:
        named.add("reference_persistence")
    # Use the same learned residual correction with the single-person update
    # removed, and the same posterior without its learned residual correction.
    if "/binding_posterior/" in nomination:
        prefix, core = nomination.split("/binding_posterior/")
        population = prefix + "/published/" + core.split("/")[0]
        named.update(
            [population, "binding_posterior/" + core, "without_reference/" + population]
        )
    for prefix in (
        "empirical/",
        "public/boosted/",
        "public/tabicl/",
        "public/tabdpt/",
        "public/kumo_small/",
        "public/kumo_medium/",
        "public/kumo_large/",
        "affinity/",
        "offset/",
        "log_odds/",
    ):
        valid = [i for i, n in enumerate(names) if n.startswith(prefix)]
        if valid:
            named.add(names[min(valid, key=lambda i: point[i])])
    named.update(names[idx[np.argmin(point[idx])]] for idx in rivals.values())
    named = sorted(named.intersection(names))
    paired = np.array([names.index(n) for n in named])
    bootstrap = {k: np.empty(repetitions) for k in rivals}
    # Ordinary paired intervals on named contrasts need fewer draws than the
    # 1.28e-5 tail in the prespecified family correction.
    paired_reps = min(repetitions, 20000)
    fixed = np.empty((paired_reps, len(named)))
    rng = np.random.default_rng(2026120762)
    for start in range(0, repetitions, 128):
        size = min(128, repetitions - start)
        counts = rng.multinomial(
            len(people), np.full(len(people), 1 / len(people)), size=size
        )
        scores = (counts.astype(float) @ errors) / len(people)
        delta = scores - scores[:, [nominee]]
        for k, pos in rivals.items():
            bootstrap[k][start : start + size] = delta[:, pos].min(1)
        if start < paired_reps:
            track = min(size, paired_reps - start)
            fixed[start : start + track] = delta[:track, paired]
    for k, pos in rivals.items():
        best = pos[np.argmin(point[pos])]
        wins = errors[:, best] - errors[:, nominee]
        answer[k] = {
            "strongest": names[best],
            "MAE": float(point[best]),
            "gain": float(point[best] - point[nominee]),
            "paired_reselected_95": np.quantile(bootstrap[k], [0.025, 0.975]).tolist(),
            "family_lower": float(np.quantile(bootstrap[k], 0.05 / (62 * 63))),
            "minimum_bootstrap": float(bootstrap[k].min()),
            "participant_wins": int(np.sum(wins > 1e-12)),
            "participant_ties": int(np.sum(np.abs(wins) <= 1e-12)),
        }
    answer["named"] = {
        n: {
            "MAE": float(point[i]),
            "gain": float(point[i] - point[nominee]),
            "paired_95": np.quantile(fixed[:, j], [0.025, 0.975]).tolist(),
        }
        for j, (n, i) in enumerate(zip(named, paired, strict=True))
    }
    answer["bootstrap_draws"] = repetitions
    return answer


def score(source, model, auth, repetitions):
    seal = model / "joint_seal.json"
    if digest(seal) != auth:
        raise ValueError("Incorrect joint numerical receipt")
    receipt = json.loads((source / "held_receipt.json").read_text())
    if receipt["joint_sha256"] != auth or receipt["held_sha256"] != digest(
        source / "held.csv"
    ):
        raise ValueError("Different physical release")
    issue = json.loads(seal.read_text())
    roster = pd.read_csv(source / "roster.csv", dtype={"person": str}).set_index("id")
    original = pd.read_csv(source / "held.csv", dtype={"person": str}).set_index("id")
    references = pd.read_csv(
        source / "references.csv", dtype={"person": str}
    ).set_index("id")
    answer = {
        "family": 62,
        "joint_sha256": auth,
        "held_sha256": receipt["held_sha256"],
        "domains": {},
    }
    for domain, filename in issue["banks"].items():
        if digest(model / filename) != issue["files"][filename]:
            raise ValueError("Changed forecast bank")
        with np.load(model / filename, allow_pickle=False) as z:
            p = z["values"]
            names = z["names"].tolist()
            ids = z["ids"].tolist()
        samples = roster.loc[ids].copy()
        samples["so2"] = original.loc[ids, "measured_so2"]
        samples["reference_temperature"] = samples.role.map(roster.temperature)
        samples["reference_so2"] = samples.role.map(references.measured_so2)
        nominee = issue["nominees"][domain]
        site_reports = {}
        for site in ("Davis", "Istanbul"):
            site_rows = samples.site == site
            keep = site_rows & samples.so2.notna()
            rows = samples.loc[keep]
            block = score_panel(
                rows.so2.to_numpy(),
                p[:, keep],
                rows.person.to_numpy(),
                names,
                nominee,
                repetitions,
            )
            block["unobserved_ids"] = samples.index[
                site_rows & samples.so2.isna()
            ].tolist()
            subsets = {
                "conditioned_roster": rows.role != "unpaired",
                "measured_below90": rows.so2 < 90,
                "measured_90_or_higher": rows.so2 >= 90,
                "reference_below90": rows.reference_so2 < 90,
                "reference_90_or_higher": rows.reference_so2 >= 90,
            }
            if site == "Davis":
                subsets.update(
                    {
                        "exact37_pair": (rows.temperature == 37)
                        & (rows.reference_temperature == 37),
                        "neonatal": rows.age_months <= 1,
                        "other_children": rows.age_months.between(2, 215),
                        "adults": rows.age_months >= 216,
                    }
                )
            small = {}
            for name, subset in subsets.items():
                if not subset.any():
                    continue
                _, avg = participant_errors(
                    rows.loc[subset, "so2"].to_numpy(),
                    p[:, keep][:, subset],
                    rows.loc[subset, "person"].to_numpy(),
                )
                error = avg.mean(0)
                i = names.index(nominee)
                others = np.flatnonzero(np.arange(len(names)) != i)
                strongest = others[np.argmin(error[others])]
                small[name] = {
                    "participants": len(avg),
                    "specimens": int(subset.sum()),
                    "nominee_MAE": float(error[i]),
                    "rank": 1 + int(np.sum(error < error[i] - 1e-12)),
                    "strongest": names[strongest],
                    "strongest_MAE": float(error[strongest]),
                }
            block["subsets"] = small
            block["pressure_sensitivity"] = {}
            for kind in ["unadjusted"] if site == "Davis" else ["assume36", "assume38"]:
                name = f"parts/{domain}_{kind}.npz"
                if digest(model / name) != issue["files"][name]:
                    raise ValueError("Changed pressure sensitivity")
                with np.load(model / name) as alt:
                    altids = alt["ids"].tolist()
                    numerical = alt["values"][alt["names"].tolist().index(nominee)]
                if altids != samples.index[site_rows].tolist():
                    raise ValueError("Different pressure-sensitivity roster")
                _, err = participant_errors(
                    rows.so2.to_numpy(),
                    numerical[samples.loc[site_rows, "so2"].notna()][None, :],
                    rows.person.to_numpy(),
                )
                block["pressure_sensitivity"][kind] = {
                    "MAE": float(err.mean()),
                    "participants": len(err),
                }
            site_reports[site] = block
        answer["domains"][domain] = {"nominee": nominee, "sites": site_reports}
    (model / "scores.json").write_text(
        json.dumps(answer, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("auth")
    cli.add_argument("--repetitions", default=1000000, type=int)
    score(**vars(cli.parse_args()))
