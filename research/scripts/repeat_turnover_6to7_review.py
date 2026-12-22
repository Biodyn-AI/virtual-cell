"""Independently audit the issued 24-hour predictions against physical acquisitions."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_turnover_6to7_acquire import registered_sources
from repeat_turnover_6to7_data import SITES, physical_sources
from repeat_turnover_6to7_preprocess import verify_deposit
from repeat_turnover_censoring import NOMINEE, TASKS
from repeat_turnover_controls_review import summarize
from repeat_turnover_external_review import cluster_interval
from repeat_turnover_timed_score import verify_release


def native_receipt(folder, sources, registry):
    original = json.loads((folder / "deposited_originals.json").read_text())
    if set(original) != {source.name for source in sources}:
        raise ValueError(f"File roster differs from the original assay {folder.name}")
    for path in sources:
        hashes = original[path.name]
        if hashes["deposit_sha1"] != registry[path.name]:
            raise ValueError(f"PRIDE checksum differs for {path.name}")
        sidecar = path.with_name(path.name + ".sha256")
        if sidecar.exists():
            if not path.is_file() or sidecar.read_text().strip() != hashes["sha256"]:
                raise ValueError(f"Native transfer differs for {path.name}")
        elif path.suffix in (".xml", ".raw"):
            # Madrid's initial archived measurement kept the native contents under these names.
            alias = "source.raw" if path.suffix == ".raw" else "search.xml"
            verify_deposit(folder / alias, hashes["sha256"], hashes["deposit_sha1"])
        else:
            raise ValueError(f"Missing native transfer receipt for {path.name}")
    return original


def original_chain(root, site, registry):
    checksums = {}
    for stage, age in (("early", "early"), ("local", "late")):
        paths = [p for p, _ in registered_sources(root, site, age)]
        physical = [
            row for series in physical_sources(root, site, stage) for row in series
        ]
        if len(physical) * 2 != len(paths):
            raise ValueError("Incomplete physical assay roster")
        for i, (folder, _) in enumerate(physical):
            signed = native_receipt(folder, paths[2 * i : 2 * i + 2], registry)
            if signed.keys() & checksums.keys():
                raise ValueError("Original native file occurs twice")
            checksums.update(signed)
    return checksums


def name_order(source, issued):
    source_names = [str(g).upper() for g in source]
    target_names = [str(g).upper() for g in issued]
    lookup = {name: i for i, name in enumerate(source_names)}
    if (
        len(lookup) != len(source_names)
        or len(set(target_names)) != len(target_names)
        or set(target_names) != set(lookup)
    ):
        raise ValueError("Gene identifiers collide or the complete rosters differ")
    return np.array([lookup[g] for g in target_names], dtype=int)


def read_held(root, site, ids):
    with (
        np.load(root / f"{site}_blind.npz") as early,
        np.load(root / f"{site}_truth.npz") as truth,
    ):
        truth_order = name_order(truth["ids"], early["ids"])
        if not np.array_equal(early["physical"], truth["physical"]):
            raise ValueError("Physical measurement labels differ")
        role = early["anchor"]
        late = truth["late"][truth_order]
        if np.isfinite(late[role]).any():
            raise ValueError("Held results include calibration values")
        order = name_order(early["ids"][~role], ids)
        physical = early["physical"] != ""
        if np.isfinite(truth["late"][:, ~physical]).any():
            raise ValueError("Nonexistent physical sample contains a target")
        return late[~role][order][:, physical], early["physical"][physical].tolist()


def acquisition_scores(ids, estimate, obs, names, candidate, labels, complexes, draws):
    good = np.isfinite(obs).any(1)
    report = {
        "issued": len(ids),
        "measured": int(good.sum()),
        "physical_series": labels,
    }
    if not good.any():
        return report
    ids, estimate, obs = ids[good], estimate[good], obs[good]
    audit = summarize(ids, estimate, obs)
    scores = np.array(audit["scores"])
    nomination = names.index(candidate)
    rivals = np.arange(len(names)) != nomination
    best = np.flatnonzero(rivals)[np.argmin(scores[rivals])]
    reference = audit["repeat"]
    if "models" in reference:
        reference["models"] = dict(zip(names, reference["models"]))
    by_gene = {}
    for complex_id, members in complexes.items():
        for gene in set(members):
            by_gene.setdefault(gene, []).append((len(members), complex_id))
    complexes_per_gene = np.array(
        [min(by_gene[g])[1] if g in by_gene else "@" + g for g in ids]
    )
    intervals = {
        label: cluster_interval(estimate, obs, ids, units, nomination, draws)
        for label, units in (("gene_dish", ids), ("complex_dish", complexes_per_gene))
    }
    omits = {}
    if len(labels) > 1:
        for i, label in enumerate(labels):
            reduced = np.delete(obs, i, axis=1)
            if np.isfinite(reduced).any():
                partial = summarize(ids, estimate, reduced)
                omits[label] = {
                    "genes": partial["proteins"],
                    "scores": dict(zip(names, partial["scores"])),
                }
    report.update(
        scores=dict(zip(names, scores.tolist())),
        best=names[best],
        rank=int(1 + (scores < scores[nomination] - 1e-12).sum()),
        gain_vs_best=float(scores[best] - scores[nomination]),
        held_dish_reference=reference,
        omit_physical=omits,
        independent_intervals=intervals,
    )
    return report


def read_bank(root, site):
    with np.load(root / "forecasts" / f"{site}.npz") as plain:
        names = plain["names"].tolist()
        ids, anchors, values = plain["ids"], plain["anchors"], plain["values"]
    if (
        values.shape != (len(ids), len(names))
        or len(names) != len(set(names))
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid issued numeric matrix")
    expanded = dict(zip(names, values.T))
    for task in TASKS:
        with np.load(root / "censoring" / f"{site}_{task}.npz") as bank:
            cols = bank["names"].tolist()
            if (
                not np.array_equal(bank["ids"], ids)
                or not np.array_equal(bank["anchors"], anchors)
                or set(cols) & expanded.keys()
                or len(cols) != len(set(cols))
                or not np.isfinite(bank["values"]).all()
            ):
                raise ValueError(f"{site} {task} has unmatched shared inputs")
            if bank["values"].shape != (len(ids), len(cols)):
                raise ValueError("Censoring forecast axes differ")
            expanded.update(zip(cols, bank["values"].T))
    center = [
        expanded["censoring/" + key]
        for key in (
            "tabicl/direct/median",
            "tabdpt/direct/median",
            "tabicl/residual/median",
        )
    ]
    expanded["censoring/public_average"] = (center[0] + center[1]) / 2
    expanded[NOMINEE] = (center[0] + center[1] + center[2]) / 3
    return (
        ids,
        anchors,
        names,
        values,
        list(expanded),
        np.column_stack(list(expanded.values())),
    )


def early_groups(early):
    average = np.nanmean(early, axis=1)
    cuts = np.quantile(average, [0.25, 0.5, 0.75])
    return cuts, np.searchsorted(cuts, average, side="right"), np.isfinite(early).sum(1)


def residual_profile(early, observed, bank, names, nominees):
    """Signed errors by prospectively defined early strata, descriptive only."""
    _, quartile, series = early_groups(early)
    measurable = np.isfinite(observed).any(1)

    def summary(mask):
        used = mask & measurable
        out = {"issued": int(mask.sum()), "measured": int(used.sum())}
        if used.any():
            target = np.nanmean(observed[used], axis=1)
            error = bank[used] - target[:, None]
            mae = np.abs(error).mean(0)
            out["observed_mean"] = float(target.mean())
            out["best_bank_mae"] = float(mae.min())
            out["best_bank_method"] = names[int(np.argmin(mae))]
            out["models"] = {
                name: {
                    "mae": float(mae[names.index(name)]),
                    "bias": float(error[:, names.index(name)].mean()),
                }
                for name in nominees
            }
        return out

    return {
        "early_quartile": [summary(quartile == i) for i in range(4)],
        "early_series": {str(v): summary(series == v) for v in np.unique(series)},
    }


def endpoint_coverage(early, late):
    """Report which issued proteins have observable targets, conditioning only on early information."""
    if early.shape != late.shape or not np.isfinite(early).any(1).all():
        raise ValueError("Incompatible acquisition axes for endpoint coverage")
    early_slots = np.isfinite(early)
    late_slots = np.isfinite(late)

    def counts(mask):
        return {
            "issued": int(mask.sum()),
            "measured": int(late_slots[mask].any(1).sum()),
            "paired_physical_slots": int((early_slots[mask] & late_slots[mask]).sum()),
        }

    cuts, bins, series = early_groups(early)
    return {
        "all": counts(np.ones(len(early), bool)),
        "early_old_fraction_quartile_boundaries": cuts.tolist(),
        "by_early_quartile": [counts(bins == i) for i in range(4)],
        "by_observed_early_series": {
            str(v): counts(series == v) for v in np.unique(series)
        },
    }


def evaluate(root, draws):
    verify_release(root)
    selected = json.loads((root / "nomination.json").read_text())["nominee"]
    complexes = json.loads((root / "complexes.json").read_text())
    registry = json.loads((root / "source/deposit_sha1.json").read_text())
    original_names = set()
    report = {}
    for site in SITES:
        ids, anchors, names, values, all_names, all_values = read_bank(root, site)
        observed, labels = read_held(root, site, ids)
        with np.load(root / f"{site}_local.npz") as local:
            role = local["anchor"]
            usable = np.isfinite(local["late_cal"]).any(1)
            name_order(local["ids"][usable], anchors)
            if np.any(usable & ~role):
                raise ValueError(
                    "Local calibration does not agree with the sealed banks"
                )
        with np.load(root / f"{site}_blind.npz") as early:
            role = early["anchor"]
            order = name_order(early["ids"][~role], ids)
            e = early["early"][~role][order][:, early["physical"] != ""]
        originals = original_chain(root, site, registry)
        if original_names & originals.keys():
            raise ValueError(
                "Physical native file was reused across laboratories or cell types"
            )
        original_names.update(originals)
        sections = {
            "coverage": endpoint_coverage(e, observed),
            "native_files": originals,
            "residual_profile": residual_profile(
                e, observed, all_values, all_names, [selected, NOMINEE]
            ),
        }
        for tag, nom, bank, columns in (
            ("time_aware", selected, values, names),
            ("time_aware_expanded", selected, all_values, all_names),
            ("censoring_expanded", NOMINEE, all_values, all_names),
        ):
            sections[tag] = acquisition_scores(
                ids, bank, observed, columns, nom, labels, complexes, draws
            )
        report[site] = sections
    if original_names != set(registry):
        raise ValueError("Not every registered native source was verified")
    return report


def score_agreement(main, independent, remote):
    models = main["scores"]
    remote_scores = dict(zip(remote["methods"], remote["mae"], strict=True))
    if (
        set(models) != set(independent["scores"])
        or not models.keys() <= remote_scores.keys()
        or not main["issued"] == independent["issued"] == remote["issued"]
        or not main["scored"] == independent["measured"] == remote["measured"]
        or main["rank"] != independent["rank"]
    ):
        raise ValueError("Prediction field, rank or physical denominator differs")
    largest = max(
        abs(other - row["mae"])
        for name, row in models.items()
        for other in (independent["scores"][name], remote_scores[name])
    )
    gain_difference = abs(main["gain"] - independent["gain_vs_best"])
    if max(largest, gain_difference) >= 1e-12:
        raise ValueError("Independent numerical scores differ")
    return {
        "scores": len(models),
        "max_abs_score_difference": largest,
        "gain_difference": gain_difference,
    }


def compare(root):
    verify_release(root)
    official = json.loads((root / "scores.json").read_text())
    independent = json.loads(
        (root / "controls/independent_physical_results.json").read_text()
    )
    result = {}
    for site, site_report in official.items():
        other = independent[site]
        remote = json.loads(
            (root / "controls" / f"{site}_remote_scores.json").read_text()
        )
        expanded = site_report["expanded_field"]
        result[site] = {
            section: score_agreement(metrics, other[section], remote)
            for section, metrics in (
                ("time_aware", site_report),
                ("time_aware_expanded", expanded["time_aware_in_expanded_field"]),
                ("censoring_expanded", expanded["censoring"]),
            )
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--draws", type=int, default=16384)
    p.add_argument(
        "--compare",
        action="store_true",
        help="Compare the official, independent and RunPod scores after all three runs.",
    )
    a = p.parse_args()
    if a.compare:
        saved = a.root / "controls/independent_agreement.json"
        values = compare(a.root)
    else:
        saved = a.root / "controls/independent_physical_results.json"
        values = evaluate(a.root, a.draws)
    saved.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
