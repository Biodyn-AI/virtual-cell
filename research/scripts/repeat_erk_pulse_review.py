"""Freeze both ERK forecast panels before deriving any receiving fluorescence change."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from repeat_dry_mass_score import immutable
from repeat_erk_pulse_public import event_panels, save_bank
from repeat_erk_pulse_source import bern_rows, curie_rows, digest, phase_minutes
from repeat_erk_pulse_kinetics import NOMINEE

MODEL = "kinetics/" + NOMINEE
ALPHA = 0.05 / (41 * 42)
COMMON = {"kinetics": 4, "classical": 26, "published_dynamics": 6}
PRIMARY = {
    **COMMON,
    "boosted": 6,
    "matched_context": 4,
    "chronos2": 4,
    "chronos3": 4,
    "tabicl": 8,
    "tabdpt": 8,
    "kumo_small": 8,
    "kumo_medium": 8,
    "kumo_large": 8,
}
VARIANTS = {"primary": PRIMARY, "one_frame": COMMON}


def registered_names(task):
    """Expand the prespecified comparator roster into exact stored forecast names."""
    native = {
        "virtual_cell/" + n
        for n in (
            "individual_reporter_response",
            "without_personal_amplitude",
            "without_recovery",
            "without_start",
        )
    }
    if task == "kinetics":
        return native
    if task == "matched_context":
        return {"cal4096/" + n for n in native}
    if task == "classical":
        return {
            "autoregression/extrapolated_pretrend",
            "balanced_4096/extra_trees",
            "persistence/zero_change",
            "full/extra_trees",
            "impulse/ARX",
            "impulse/schedule",
            *("full/boosted_" + loss for loss in ("absolute_error", "squared_error")),
            *(f"full/local_median_{k}" for k in (4, 16, 32)),
            *(f"full/ridge_{k}" for k in (1, 16, 128)),
            *(
                "historical/" + n
                for n in (
                    "acquisition_dose",
                    "field_dose",
                    "global_median",
                    "other_acquisition_same_schedule",
                    "site_dose",
                )
            ),
            *(
                "personal/" + n
                for n in ("last_response", "matched_dose_median", "personal_median")
            ),
            *(f"personal/dose_adjusted_shrink_{k}" for k in (0, 1, 4, 12)),
        }
    if task == "published_dynamics":
        return {
            "linear_system/ARX",
            "linear_system/schedule",
            *(
                "published/" + n
                for n in (
                    "direct_nuclear_readout",
                    "affine",
                    "initial_state_calibrated",
                    "individual",
                )
            ),
        }
    if task == "boosted":
        return {
            f"{m}/{mode}"
            for m in ("xgboost", "lightgbm", "catboost")
            for mode in ("direct", "residual")
        }
    if task in ("chronos2", "chronos3"):
        return {
            f"{m}/{n}"
            for m in ("native", "calibrated")
            for n in ("central_mean", "median")
        }
    if task not in ("tabdpt", "tabicl", "kumo_small", "kumo_medium", "kumo_large"):
        raise ValueError(f"Unknown registered method family {task}")
    statistics = (
        ("quantile_average", "median")
        if task.startswith("kumo_")
        else ("mean", "median")
    )
    return {
        f"{scope}/{mode}/{stat}"
        for scope in ("balanced", "acquisition_dose")
        for mode in ("direct", "residual")
        for stat in statistics
    }


BOUND_INPUTS = {
    "registered_plan.md",
    "source_physical.json",
    "events/registry.json",
    "fields/early_registry.json",
    "repro/comparator_roster.md",
    "repro/kinetic_model_specification.md",
    "repro/curie_ode_response.csv",
    "repro/score_original_ode.m",
    "repro/curie_published_ode/publisher_files.json",
    *(
        "repro/issuing_code/repeat_erk_pulse_" + n + ".py"
        for n in (
            "source",
            "events",
            "kinetics",
            "public",
            "benchmarks",
            "odes",
            "review",
        )
    ),
}


def validate_bank(path, ids, expected):
    with np.load(path) as bank:
        if not np.array_equal(bank["ids"], np.asarray(ids, str)):
            raise ValueError(f"{path.name} differs from the physical roster")
        names, values = bank["names"].tolist(), bank["values"]
    count = expected if isinstance(expected, int) else len(expected)
    if (
        len(set(names)) != count
        or len(names) != count
        or (not isinstance(expected, int) and set(names) != expected)
    ):
        raise ValueError(f"{path.name} has missing or repeated methods")
    if values.shape != (len(ids), count) or not np.isfinite(values).all():
        raise ValueError(f"{path.name} has an incomplete numerical forecast")
    return names, values


def verify_published_equations(root):
    folder = root / "repro/curie_published_ode"
    manifest = json.loads((folder / "publisher_files.json").read_text())
    physical = json.loads((root / "source_physical.json").read_text())
    if (
        manifest["archive_sha256"]
        != physical["Curie"]["files"]["SimulationScripts.zip"]["sha256"]
    ):
        raise ValueError("The published archive and model source differ")
    originals = {
        "CORE_simulations_run.m",
        "MAIN_simulations_setup.m",
        "ode_storage_noise_combos.m",
        "results_posterior.txt",
    }
    if set(manifest["files"]) != originals:
        raise ValueError("Incomplete published model sources")
    for filename, expected in manifest["files"].items():
        if digest(folder / filename) != expected:
            raise ValueError("Changed original equation, simulator or parameters")
    return [
        str((folder / filename).relative_to(root)) for filename in sorted(originals)
    ]


def seal(root):
    bound = list(BOUND_INPUTS) + verify_published_equations(root)
    for path in (root / "repro/issuing_code").glob("*.py"):
        bound.append(str(path.relative_to(root)))
    scopes = {}
    for variant, parts in VARIANTS.items():
        _, query = event_panels(root, variant)
        if set(query.site) != {"Warsaw_Bern", "Curie"}:
            raise ValueError("Both original receiving studies are required")
        all_fields = {}
        for task in parts:
            path = root / "parts" / variant / (task + ".npz")
            names, values = validate_bank(path, query.id, registered_names(task))
            for j, name in enumerate(names):
                all_fields[task + "/" + name] = values[:, j]
            bound.append(str(path.relative_to(root)))
        if MODEL not in all_fields:
            raise ValueError("Missing registered single forecast")
        release = root / (variant + "_issued.npz")
        save_bank(release, query.id, all_fields)
        bound.append(release.name)
        scopes[variant] = {
            "methods": len(all_fields),
            "sites": query.site.value_counts().to_dict(),
        }
    immutable(
        root / "joint_seal.json",
        {
            "files": {name: digest(root / name) for name in sorted(bound)},
            "panels": scopes,
        },
    )


def verify_seal(root):
    path = root / "joint_seal.json"
    saved = json.loads(path.read_text())
    if set(saved["panels"]) != set(VARIANTS):
        raise ValueError("Both registered alignment panels must be sealed")
    for variant, parts in VARIANTS.items():
        row = saved["panels"][variant]
        if row["methods"] != sum(parts.values()) or set(row["sites"]) != {
            "Warsaw_Bern",
            "Curie",
        }:
            raise ValueError("Incomplete independent receiving field")
    required = (
        BOUND_INPUTS
        | {s + "_issued.npz" for s in VARIANTS}
        | {
            f"parts/{variant}/{part}.npz"
            for variant, parts in VARIANTS.items()
            for part in parts
        }
    )
    if required.difference(saved["files"]):
        raise ValueError("Seal is missing registered source or forecast files")
    for name, value in saved["files"].items():
        if digest(root / name) != value:
            raise ValueError("Changed issuing or registered file: " + name)
    return digest(path)


def observations(root, source):
    joint = verify_seal(root)
    manifest = json.loads((root / "source_physical.json").read_text())
    archive = source / "Bern_pulse_source.zip"
    if digest(archive) != manifest["Warsaw_Bern"]["sha256"]:
        raise ValueError("Warsaw/Bern instrument archive changed")
    register = json.loads((root / "fields/early_registry.json").read_text())
    extracted = {}
    for field, stamp in register.items():
        record = root / "fields" / field / "source_registry.json"
        if digest(record) != stamp:
            raise ValueError("Changed physical register")
        info = json.loads(record.read_text())["field"]
        curie = info["site"] == "Curie"
        allowed = phase_minutes(info["events"], "held", curie)
        if not allowed:
            continue
        if curie:
            for suffix in ("NucleiIDs", "ERKintensities"):
                name = field + "_" + suffix + ".csv"
                if (
                    digest(source / ("Curie_" + name))
                    != manifest["Curie"]["files"][name]["sha256"]
                ):
                    raise ValueError("Changed Curie physical source")
            table, audit = curie_rows(source, field, allowed)
        else:
            table, audit = bern_rows(archive, info["file"], allowed)
        if (
            table.duplicated(["track", "minute"]).any()
            or not set(table.minute) <= allowed
        ):
            raise ValueError("Ambiguous physical endpoint")
        destination = root / "held_photometry"
        destination.mkdir(exist_ok=True)
        output = destination / (field + ".csv.gz")
        table.to_csv(output, index=False, compression={"method": "gzip", "mtime": 0})
        extracted[field] = {"sha256": digest(output), "audit": audit}
    for variant in VARIANTS:
        _, query = event_panels(root, variant)
        outcome = pd.Series(np.nan, index=query.index)
        for field, ix in query.groupby("field").indices.items():
            obs = pd.read_csv(
                root / "held_photometry" / (field + ".csv.gz"),
                float_precision="round_trip",
            )
            measured = obs.set_index(["track", "minute"]).nucleus
            q = query.iloc[ix]
            shift = 2 if variant == "one_frame" and q.site.iloc[0] == "Curie" else 0
            k = pd.MultiIndex.from_arrays(
                [q.track, q.minute + 10 + shift], names=["track", "minute"]
            )
            y = measured.reindex(k).to_numpy()
            valid = np.isfinite(y) & (y > 0)
            outcome.iloc[ix[valid]] = np.log2(q.baseline.to_numpy()[valid] / y[valid])
        pd.DataFrame({"id": query.id, "response": outcome}).to_csv(
            root / (variant + "_truth.csv"), index=False
        )
    immutable(
        root / "truth_receipt.json",
        {
            "joint_sha256": joint,
            "physical": extracted,
            "observed": {s: digest(root / (s + "_truth.csv")) for s in VARIANTS},
        },
    )


def comparison(scores, nominee):
    opponents = scores.drop(nominee)
    best = opponents.idxmin()
    return {
        "strongest": str(best),
        "competitor_mae": float(opponents[best]),
        "nominee_mae": float(scores[nominee]),
        "gain": float(opponents[best] - scores[nominee]),
        "nominee_rank": 1 + int((opponents < scores[nominee]).sum()),
    }


def coverage(frame, valid):
    answer = {}
    for field, ix in frame.groupby("field").indices.items():
        all_rows, measured = frame.iloc[ix], frame.iloc[ix[valid[ix]]]
        answer[field] = {
            "issued": len(ix),
            "measured": len(measured),
            "issued_tracks": int(all_rows.track.nunique()),
            "measured_tracks": int(measured.track.nunique()),
            "issued_events": int(all_rows.minute.nunique()),
            "measured_events": int(measured.minute.nunique()),
        }
    return answer


def acquisition_inference(date_errors, nominee, family_alpha=ALPHA):
    n = len(date_errors)
    if not 1 <= n <= 6 or not np.isfinite(date_errors.to_numpy()).all():
        raise ValueError("Invalid acquisition-level score")
    rivals = date_errors.drop(columns=nominee)
    gains = rivals.subtract(date_errors[nominee], axis=0).to_numpy()
    # Exact support of the acquisition bootstrap, including duplicate draws.
    choices = np.asarray(list(itertools.product(range(n), repeat=n)))
    # Six acquisition dates have 46,656 ordered bootstrap draws. Compute in
    # blocks to keep the temporary date × competitor arrays small.
    draws = np.concatenate(
        [gains[choices[a : a + 512]].mean(axis=1) for a in range(0, len(choices), 512)]
    )
    best = draws.min(axis=1)
    pair = np.quantile(draws, [0.025, 0.975], axis=0, method="inverted_cdf")
    return {
        "independent_acquisitions": n,
        "bootstrap_support": len(choices),
        "mae": date_errors.mean().to_dict(),
        "per_acquisition": date_errors.to_dict(orient="index"),
        "acquisition_comparison": {
            k: comparison(v, nominee) for k, v in date_errors.iterrows()
        },
        "leave_one_acquisition_out": {
            k: comparison(date_errors.drop(k).mean(), nominee)
            for k in date_errors.index
            if n > 1
        },
        "strongest": str(rivals.mean().idxmin()),
        "strongest_reselected_95": np.quantile(
            best, [0.025, 0.975], method="inverted_cdf"
        ).tolist(),
        "family_adjusted_lower": float(
            np.quantile(best, family_alpha, method="inverted_cdf")
        ),
        "paired_95": dict(zip(rivals.columns, pair.T.tolist(), strict=True)),
        "best_possible_one_sided_sign_p": 2.0**-n,
    }


def nested_sensitivity(events, nominee, seed):
    rng = np.random.default_rng(seed)
    by_batch = {}
    for acquisition, acq in events.groupby(level="acquisition"):
        fields = acq.index.get_level_values("field").unique().tolist()
        # A given logged pulse can be shared by multiple fields of view.
        # Resample its time jointly within the matching physical schedule.
        scheduled = {}
        for field in fields:
            tag = field.rsplit("_period", 1)[1] if "_period" in field else "graded"
            scheduled.setdefault(tag, []).append(field)
        means = {}
        for subset in scheduled.values():
            block = acq[acq.index.get_level_values("field").isin(subset)]
            times = np.unique(block.index.get_level_values("minute"))
            counts = rng.multinomial(
                len(times), np.full(len(times), 1 / len(times)), size=4096
            )
            for field in subset:
                table = block.xs(
                    (acquisition, field), level=["acquisition", "field"]
                ).reindex(times)
                ok = table.iloc[:, 0].notna().to_numpy()
                w = counts[:, ok]
                total = w.sum(axis=1)
                # If a sparse field has no selected event, keep that draw undefined.
                means[field] = np.divide(
                    w @ table.to_numpy()[ok],
                    total[:, None],
                    out=np.full((len(w), table.shape[1]), np.nan),
                    where=total[:, None] > 0,
                )
        selected = rng.integers(len(fields), size=(4096, len(fields)))
        field_means = np.stack([means[k] for k in fields], axis=1)
        by_batch[acquisition] = np.nanmean(
            field_means[np.arange(4096)[:, None], selected], axis=1
        )
    batches = np.stack(list(by_batch.values()), axis=1)
    pick = rng.integers(batches.shape[1], size=(4096, batches.shape[1]))
    scores = np.nanmean(batches[np.arange(4096)[:, None], pick], axis=1)
    j = events.columns.get_loc(nominee)
    diff = np.delete(scores, j, axis=1) - scores[:, [j]]
    good = np.isfinite(diff).all(axis=1)
    return {
        "complete_draws": int(good.sum()),
        "strongest_reselected_95": np.quantile(
            diff[good].min(axis=1), [0.025, 0.975]
        ).tolist(),
    }


def score(root):
    joint = verify_seal(root)
    receipt = json.loads((root / "truth_receipt.json").read_text())
    if receipt["joint_sha256"] != joint:
        raise ValueError("Different numerical release")
    reports = {}
    for variant, methods in VARIANTS.items():
        _, query = event_panels(root, variant)
        path = root / (variant + "_truth.csv")
        if digest(path) != receipt["observed"][variant]:
            raise ValueError("Changed outcome")
        truth = pd.read_csv(path, float_precision="round_trip")
        if not np.array_equal(truth.id, query.id):
            raise ValueError("Outcome roster changed")
        names, bank = validate_bank(
            root / (variant + "_issued.npz"),
            query.id,
            {f"{m}/{n}" for m in methods for n in registered_names(m)},
        )
        per_site = {}
        for site, ix in query.groupby("site").indices.items():
            selected = ix[np.isfinite(truth.response.to_numpy()[ix])]
            q = query.iloc[selected]
            y = truth.response.to_numpy()[selected]
            idx = pd.MultiIndex.from_frame(q[["acquisition", "field", "minute"]])
            error = pd.DataFrame(
                np.abs(bank[selected] - y[:, None]), index=idx, columns=names
            )
            events = error.groupby(level=[0, 1, 2]).mean()
            dates = events.groupby(level=[0, 1]).mean().groupby(level=0).mean()
            report = acquisition_inference(dates, MODEL)
            report["nested_95"] = nested_sensitivity(
                events, MODEL, 4100 + (site == "Curie")
            )
            report["issued"], report["measured"] = len(ix), len(selected)
            report["field_coverage"] = coverage(
                query.iloc[ix], np.isfinite(truth.response.to_numpy()[ix])
            )
            field_error = events.groupby(level="field").mean()
            report["field_mae"] = field_error.to_dict(orient="index")
            report["field_comparison"] = {
                k: comparison(row, MODEL) for k, row in field_error.iterrows()
            }
            by_event = pd.DataFrame(
                {"track": q.track.to_numpy(), "y": y}, index=idx
            ).sort_values("track")
            aligned = by_event.groupby(level=[0, 1, 2]).y.transform(
                lambda v: np.roll(v, 1) if len(v) > 1 else np.nan
            )
            reference = (
                (by_event.y - aligned)
                .abs()
                .groupby(level=[0, 1, 2])
                .mean()
                .groupby(level=[0, 1])
                .mean()
                .groupby(level=0)
                .mean()
            )
            report["different_cell_reference_mae"] = float(reference.mean())
            report["exact_nominee_aliases"] = [
                n
                for j, n in enumerate(names)
                if n != MODEL
                and np.array_equal(bank[ix, j], bank[ix, names.index(MODEL)])
            ]
            per_site[site] = report
        reports[variant] = per_site
    immutable(root / "scores.json", {"joint_sha256": joint, "reports": reports})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["seal", "held", "score"])
    p.add_argument("--source", type=Path)
    a = p.parse_args()
    if a.stage == "seal":
        seal(a.root)
    elif a.stage == "held":
        observations(a.root, a.source)
    else:
        score(a.root)
