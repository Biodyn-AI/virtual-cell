"""Enroll previously unquantified proteins from frozen early measurements and gate their late assays."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_6to7_data import SITES, physical_sources, role, verify_fraction
from repeat_turnover_external_data import digest
from repeat_turnover_fractionation import mascot_psms, physical_panel, search_protocol
from repeat_turnover_raw_silac import assign, identifications, pairs, scan_times


def save_npz(path, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, **columns)
    if path.exists():
        if digest(partial) != digest(path):
            raise ValueError(f"Existing numeric freeze differs: {path.name}")
        partial.unlink()
    else:
        partial.replace(path)


def save_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Existing receipt differs: {path.name}")
        return
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def evidence_rows(part, physical, fraction):
    if part["source_search"]["status"] != "eligible":
        if part["channel_traces"] or part["peptide_ratios"]:
            raise ValueError("Observation attached to unavailable original search")
        return []
    pairs_by_sequence = {(g, p): v for g, p, v in part["peptide_ratios"]}
    rows = []
    for gene, sequence, old, new in part["channel_traces"]:
        direct = pairs_by_sequence.pop((gene, sequence), np.nan)
        rows.append(
            {
                "gene": gene,
                "sequence": sequence,
                "physical": physical,
                "fraction": fraction,
                "direct": direct,
                "old": old,
                "new": new,
                "envelope": old / (old + new) if old > 0 and new > 0 else np.nan,
            }
        )
    if pairs_by_sequence:
        raise ValueError("Direct isotope pair has no corresponding searched peptide")
    return rows


def early_panels(site, rows, local_core, global_core):
    # Collapse repeated fractions of the same sequence before counting independent peptides.
    per_sequence = rows.groupby(["physical", "gene", "sequence"], sort=False).agg(
        direct=("direct", "median"),
        envelope=("envelope", "median"),
        old=("old", "max"),
        new=("new", "max"),
    )
    per_sequence[["old", "new"]] = per_sequence[["old", "new"]].where(
        per_sequence[["old", "new"]] > 0
    )
    groups = per_sequence.groupby(level=["gene", "physical"]).agg(
        direct_fraction=("direct", "median"),
        envelope_fraction=("envelope", "median"),
        direct_peptides=("direct", "count"),
        envelope_peptides=("envelope", "count"),
        searched_peptides=("direct", "size"),
        old_peptides=("old", "count"),
        new_peptides=("new", "count"),
        old_intensity=("old", "median"),
        new_intensity=("new", "median"),
    )
    core = set(groups.loc[groups.direct_peptides >= 2].index.get_level_values("gene"))
    if core != local_core or not core <= global_core:
        raise ValueError("Computed two-peptide set differs from original early cohort")
    one_pair = set(
        groups.loc[groups.direct_peptides == 1].index.get_level_values("gene")
    )
    envelope = set(
        groups.loc[groups.envelope_peptides > 0].index.get_level_values("gene")
    )
    ids = np.asarray(sorted((one_pair | envelope) - core))
    hour, physical = SITES[site]
    all_columns = {
        key: groups[key]
        .unstack()
        .reindex(index=ids, columns=range(4))
        .to_numpy(dtype=float)
        for key in groups
    }
    direct, env = all_columns["direct_fraction"], all_columns["envelope_fraction"]
    early = np.where(np.isfinite(direct), direct, env)
    rsd = np.full(len(ids), np.nan)
    repeated = np.isfinite(early).sum(1) > 1
    rsd[repeated] = np.nanstd(early[repeated], axis=1, ddof=1) / np.nanmean(
        early[repeated], axis=1
    )
    primary = np.asarray([g not in global_core for g in ids])
    axes = dict(
        ids=ids,
        gene=ids,
        group=ids,
        hours=np.full(len(ids), hour),
        anchor=np.asarray([role(g) for g in ids]),
        stratum=np.where(np.isfinite(direct).any(1), "one_pair", "envelope_only"),
        globally_disjoint=primary,
        early=early,
        early_rsd=rsd,
        **all_columns,
    )
    labels = np.array(physical + [""] * (4 - len(physical)))
    return (
        {key: value[primary] for key, value in axes.items()} | {"physical": labels},
        axes | {"physical": labels},
    )


def build(root, native):
    source = root / "source"
    source.mkdir(parents=True, exist_ok=True)
    global_core = set()
    core_by_site = {}
    original = {}

    def bind(path):
        original[str(path.relative_to(native))] = digest(path)

    for site in SITES:
        path = native / f"{site}_blind.npz"
        bind(path)
        with np.load(path) as old:
            core_by_site[site] = set(old["ids"])
            global_core.update(core_by_site[site])
        for extra in (
            native / f"{site}_blind.json",
            native / "source" / f"{site}_measurement_manifest.json",
        ):
            bind(extra)
    for name in (
        "source/deposit_sha1.json",
        "source/heidelberg/registered_search_eligibility.json",
        "source/heidelberg/fraction_manifest.json",
        "source/madrid/manifest.json",
    ):
        bind(native / name)
    files = {"source/frozen_plan.md": digest(source / "frozen_plan.md")}
    enrollment = {}
    for site in SITES:
        collected = []
        receipt = json.loads((native / f"{site}_blind.json").read_text())[
            "physical_fractions"
        ]
        for physical, parts in enumerate(physical_sources(native, site, "early")):
            for i, (folder, mascot) in enumerate(parts, 1):
                path = folder / "early_fraction.json"
                bind(path)
                name = str(path.relative_to(native))
                if original[name] != receipt[name]:
                    raise ValueError("Original early protein source changed")
                part = json.loads(path.read_text())
                if "source_search" not in part:
                    part["source_search"] = (
                        {"status": "eligible"}
                        if mascot is None
                        else search_protocol(mascot)
                    )
                collected.extend(evidence_rows(part, physical, i))
        rows = pd.DataFrame(collected).sort_values(
            ["physical", "fraction", "gene", "sequence"], ignore_index=True
        )
        peptide = source / f"{site}_early_peptides.npz"
        save_npz(
            peptide,
            {
                k: rows[k].to_numpy(dtype=str if k in ("gene", "sequence") else None)
                for k in rows
            },
        )
        files[str(peptide.relative_to(root))] = digest(peptide)
        enrollment[site] = {}
        for label, folder, panel in zip(
            ("primary", "site_specific"),
            (root, root / "site_specific"),
            early_panels(site, rows, core_by_site[site], global_core),
            strict=True,
        ):
            target = folder / f"{site}_blind.npz"
            save_npz(target, panel)
            files[str(target.relative_to(root))] = digest(target)
            enrollment[site][label] = {
                k: {
                    "total": int((panel["stratum"] == k).sum()),
                    "calibration": int(
                        ((panel["stratum"] == k) & panel["anchor"]).sum()
                    ),
                }
                for k in ("one_pair", "envelope_only")
            }
    seal = {
        "native_folder": native.name,
        "native_sources": original,
        "sha256": files,
        "enrollment": enrollment,
    }
    save_json(root / "early_release.json", seal)
    print(json.dumps(enrollment), flush=True)


def late_permissions(root, site, stage):
    if stage not in ("local", "truth"):
        raise ValueError("Unrecognized late measurement stage")
    path = root / "early_release.json"
    original = (
        Path(__file__).resolve().parents[1]
        / "results/repeat_turnover_sparse_early_release.json"
    )
    if digest(path) != digest(original):
        raise ValueError("Sparse numeric source no longer matches preregistration")
    seal = json.loads(path.read_text())
    native = root.parent / seal["native_folder"]
    for base, key in ((root, "sha256"), (native, "native_sources")):
        for relative, expected in seal[key].items():
            if digest(base / relative) != expected:
                raise ValueError(f"Frozen sparse source changed: {relative}")
    if stage == "truth":
        from repeat_turnover_sparse_score import verify_release

        verify_release(root)
    with np.load(root / "site_specific" / f"{site}_blind.npz") as f:
        ids = f["ids"]
        anchor = f["anchor"]
        if not np.array_equal(anchor, [role(g) for g in ids]):
            raise ValueError("Sparse calibration assignment changed")
        return native, set(ids[anchor if stage == "local" else ~anchor])


def late_panel(panel, measurements, permitted, stage):
    allowed = panel["anchor"] if stage == "local" else ~panel["anchor"]
    expected = set(panel["ids"][allowed])
    if not expected <= permitted or set(panel["ids"][~allowed]) & permitted:
        raise ValueError("Late stage differs from the frozen panel roster")
    if len(measurements) != int((panel["physical"] != "").sum()):
        raise ValueError("Late biological series differs from the original assay")
    late = np.full_like(panel["early"], np.nan)
    for j, physical in enumerate(measurements):
        if not set(physical) <= permitted:
            raise ValueError("Unauthorized native late gene")
        for i in np.flatnonzero(allowed):
            late[i, j] = physical.get(panel["ids"][i], np.nan)
    if stage == "local":
        return panel | {"late_cal": late}
    return {"ids": panel["ids"], "physical": panel["physical"], "late": late}


def project_late(root, site, stage):
    native, allowed = late_permissions(root, site, stage)
    output = root / "source" / ("late_" + stage) / site
    output.mkdir(parents=True, exist_ok=True)
    physical = []
    receipts = {}
    for j, series in enumerate(physical_sources(native, site, "local"), 1):
        parts = []
        for i, (folder, mascot) in enumerate(series, 1):
            verify_fraction(native, site, folder, mascot)
            calls = (
                identifications(
                    folder / "search.xml", scan_times(folder / "scans.mzML")
                )
                if site == "madrid"
                else mascot_psms(mascot)
            )
            part = assign(
                pairs(folder / "isotopes.consensusXML"),
                calls,
                permitted=allowed,
                old_is_heavy=site == "madrid",
                retain_peptides=True,
            )
            if any(g not in allowed for g, *_ in part["peptide_ratios"]):
                raise ValueError("Unauthorized late sparse peptide")
            path = output / f"series{j}_fraction{i}.json"
            save_json(path, part)
            receipts[str(path.relative_to(root))] = digest(path)
            parts.append(part)
        physical.append(physical_panel(parts))
    for folder in (root, root / "site_specific"):
        with np.load(folder / f"{site}_blind.npz") as source:
            out = late_panel(dict(source), physical, allowed, stage)
        path = folder / f"{site}_{stage}.npz"
        save_npz(path, out)
        endpoint = out["late_cal" if stage == "local" else "late"]
        record = {
            "output": digest(path),
            "early_seal": digest(root / "early_release.json"),
            "physical": SITES[site][1],
            "observed_genes": int(np.isfinite(endpoint).any(1).sum()),
            "physical_fractions": receipts,
        }
        save_json(path.with_suffix(".json"), record)
        print(path, record["observed_genes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("early", "local", "truth"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--site", choices=SITES)
    args = parser.parse_args()
    if args.stage == "early":
        build(args.root, args.native)
    elif args.site:
        project_late(args.root, args.site, args.stage)
    else:
        parser.error("A late stage requires --site")
