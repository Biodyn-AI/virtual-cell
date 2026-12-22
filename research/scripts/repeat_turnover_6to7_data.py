"""Project early, calibration and sealed query old fractions for the three external panels."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_fractionation import mascot_psms, physical_panel, search_protocol
from repeat_turnover_raw_channels import read_channels, summarize, surveys
from repeat_turnover_raw_silac import assign, identifications, pairs, scan_times

SITES = {
    "madrid": (6, ["June experiment 1"]),
    "bcell": (7, ["B-cell replicate 1", "B-cell replicate 2"]),
    "monocyte": (7, ["Monocyte replicate 1", "Monocyte replicate 2"]),
}
SIGNALS = (
    "old_intensity",
    "new_intensity",
    "old_peptides",
    "new_peptides",
    "searched_peptides",
)


def role(gene):
    return (
        int.from_bytes(
            hashlib.sha256(("vhcell-turnover-f16/" + gene.upper()).encode()).digest(),
            "big",
        )
        % 4
        == 0
    )


def permissions(root, site, stage):
    if stage not in ("early", "local", "truth"):
        raise ValueError(f"Unknown measurement stage {stage!r}")
    if stage == "early":
        return None
    if stage == "truth":
        from repeat_turnover_timed_score import verify_release

        verify_release(root)
    with np.load(root / f"{site}_blind.npz") as f:
        identifiers, anchors = f["ids"], f["anchor"]
        if not np.array_equal(anchors, [role(g) for g in identifiers]):
            raise ValueError("Frozen gene anchor assignment changed")
        return set(identifiers[anchors if stage == "local" else ~anchors])


def project(site, measured, signals):
    ids = np.array(sorted(set().union(*(set(d) for d in measured))))
    hour, labels = SITES[site]
    if len(measured) != len(labels) or len(signals) != len(labels):
        raise ValueError("Mismatch in registered physical series")
    early = np.full((len(ids), 4), np.nan)
    extras = {key: np.full_like(early, np.nan) for key in SIGNALS}
    for i, g in enumerate(ids):
        for j, (fractions, evidence) in enumerate(zip(measured, signals)):
            if g in fractions:
                early[i, j] = fractions[g]
            for key, v in evidence.get(g, {}).items():
                if v is not None:
                    extras[key][i, j] = v
    multi = np.isfinite(early).sum(1) >= 2
    error = np.full(len(ids), np.nan)
    error[multi] = np.nanstd(early[multi], axis=1, ddof=1) / np.nanmean(
        early[multi], axis=1
    )
    return {
        "ids": ids,
        "group": ids,
        "gene": ids,
        "anchor": np.array([role(g) for g in ids]),
        "early": early,
        "early_rsd": error,
        "hours": np.full(len(ids), hour),
        "physical": np.array(labels + [""] * (4 - len(labels))),
        **extras,
    }


def physical_sources(root, site, stage):
    age = "early" if stage == "early" else "late"
    if site == "madrid":
        return [[(root / "source/madrid" / age, None)]]
    source = root / "source/heidelberg"
    manifest = json.loads((source / "fraction_manifest.json").read_text())
    panels = []
    for j in (1, 2):
        group = f"{site}_{j}_{age}"
        rows = []
        for rec in manifest[group]:
            f = source / group
            rows.append((f / rec["stem"], f / rec["psm"]["name"]))
        panels.append(rows)
    return panels


def physical_dependencies(site, folder, mascot):
    search = (
        [folder / "search.xml", folder / "scans.mzML"] if site == "madrid" else [mascot]
    )
    required = [
        folder / "isotopes.consensusXML",
        folder / "local_fraction.json",
        *search,
    ]
    if site == "bcell" and folder.name == "0603_F1_R1_P90223B11_SILAC3":
        required.append(folder / "centroid_coverage.json")
    return required


def write_measurement_manifest(root, site):
    files = {}
    for physical in physical_sources(root, site, "local"):
        for folder, mascot in physical:
            for path in physical_dependencies(site, folder, mascot):
                files[str(path.relative_to(root))] = digest(path)
    path = root / "source" / f"{site}_measurement_manifest.json"
    payload = {"physical": SITES[site][1], "sha256": files}
    if path.exists() and json.loads(path.read_text()) != payload:
        raise ValueError(f"{site} measured input changed after the first calibration")
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(path)


def verify_fraction(root, site, folder, mascot):
    receipt = json.loads(
        (root / "source" / f"{site}_measurement_manifest.json").read_text()
    )["sha256"]
    for path in physical_dependencies(site, folder, mascot):
        if digest(path) != receipt.get(str(path.relative_to(root))):
            raise ValueError(f"Original calibration source changed: {path.name}")


def fraction(root, site, stage, folder=None, mascot=None):
    allowed = permissions(root, site, stage)
    physical = (
        physical_sources(root, site, stage) if folder is None else [[(folder, mascot)]]
    )
    for acquisition in physical:
        for directory, search in acquisition:
            if stage == "truth":
                verify_fraction(root, site, directory, search)
            _project_fraction(site, stage, directory, search, allowed)


def _project_fraction(site, stage, folder, mascot, allowed):
    metadata = (
        {
            "status": "eligible",
            "search_permitted_precursor_labels": {"light": True, "heavy": True},
            "psm_channel_coverage": {"light": True, "heavy": True},
        }
        if site == "madrid"
        else search_protocol(mascot)
    )
    if metadata["status"] == "eligible":
        if site == "madrid":
            psm = list(
                identifications(
                    folder / "search.xml", scan_times(folder / "scans.mzML")
                )
            )
        else:
            psm = list(mascot_psms(mascot))
        values = assign(
            pairs(folder / "isotopes.consensusXML"),
            psm,
            permitted=allowed,
            old_is_heavy=site == "madrid",
            retain_peptides=True,
        )
        if stage == "early":
            values["channel_traces"] = read_channels(
                psm,
                surveys(folder / "ms1.mzML"),
                old_is_heavy=site == "madrid",
                retain_peptides=True,
            )
    else:
        # Keep the physical fraction. Empty rows mark unavailable identifications and never enter a gene denominator.
        values = {"genes": {}, "peptide_ratios": []}
        if stage == "early":
            values["channel_traces"] = []
    values["source_search"] = metadata
    if allowed is not None and any(
        g not in allowed for g, *_ in values["peptide_ratios"]
    ):
        raise ValueError("Unauthorized local peptide row")
    dest = folder / f"{stage}_fraction.json"
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(values, separators=(",", ":"), allow_nan=False))
    tmp.replace(dest)


def export(root, site, stage):
    allowed = permissions(root, site, stage)
    physical = []
    signals = []
    source_sha = {}
    identification_coverage = {}
    for p in physical_sources(root, site, stage):
        saved = []
        traces = defaultdict(list)
        for folder, mascot in p:
            path = folder / f"{stage}_fraction.json"
            part = json.loads(path.read_text())
            source_sha[str(path.relative_to(root))] = digest(path)
            meta = part.get("source_search")
            if meta is None:
                meta = (
                    search_protocol(mascot)
                    if mascot is not None
                    else {"status": "eligible"}
                )
            identification_coverage[str(path.relative_to(root))] = meta
            if allowed is not None and any(
                g not in allowed for g, *_ in part["peptide_ratios"]
            ):
                raise ValueError("Gene roster differs from its stage")
            saved.append(part)
            for gene, sequence, old, new in part.get("channel_traces", []):
                traces[gene, sequence].append((old, new))
        physical.append(physical_panel(saved))
        signals.append(summarize(traces))
    if stage == "early":
        out = project(site, physical, signals)
        stage_name = "blind"
    else:
        with np.load(root / f"{site}_blind.npz") as f:
            out = dict(f)
        late = np.full_like(out["early"], np.nan)
        for i, g in enumerate(out["ids"]):
            if g in allowed:
                for j, p in enumerate(physical):
                    late[i, j] = p.get(g, np.nan)
        if stage == "local":
            out["late_cal"] = late
        else:
            out = {"ids": out["ids"], "physical": out["physical"], "late": late}
        stage_name = stage
    if stage == "local":
        write_measurement_manifest(root, site)
    dest = root / f"{site}_{stage_name}.npz"
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **out)
    tmp.replace(dest)
    receipt = {
        "output": digest(dest),
        "physical_fractions": source_sha,
        "identification_coverage": identification_coverage,
        "physical": SITES[site][1],
    }
    dest.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(site, stage, len(out["ids"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fraction", "all-fractions", "export"))
    p.add_argument("stage", choices=("early", "local", "truth"))
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=SITES)
    p.add_argument("--replicate", type=int, default=1)
    p.add_argument("--fraction", type=int, default=1)
    a = p.parse_args()
    if a.mode == "fraction":
        folder, mascot = physical_sources(a.root, a.site, a.stage)[a.replicate - 1][
            a.fraction - 1
        ]
        fraction(a.root, a.site, a.stage, folder, mascot)
    elif a.mode == "all-fractions":
        fraction(a.root, a.site, a.stage)
    else:
        export(a.root, a.site, a.stage)
