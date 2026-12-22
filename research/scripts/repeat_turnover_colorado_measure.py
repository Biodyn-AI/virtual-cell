"""Measure per-run heavy-water peptide envelopes before fitting any time-course model."""

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from lxml import etree
from repeat_turnover_external_data import digest
from repeat_turnover_raw_channels import surveys
from repeat_turnover_sparse_source import save_json, save_npz


def direct_old_fraction(a_t, a_zero, sites):
    """Use the independently measured unlabeled envelope and published iPSC exchange sites."""
    if not (a_zero > 0 and sites > 0):
        return np.nan
    return 1 - (a_t / a_zero - 1) / (0.94**sites - 1)


def q_cutoff(expect, decoy, maximum=0.01):
    values = np.asarray(expect)
    order = np.argsort(values, kind="stable")
    unique_end = np.r_[np.flatnonzero(np.diff(values[order])), len(order) - 1]
    d = np.cumsum(np.asarray(decoy, dtype=int)[order])[unique_end]
    targets = 1 + unique_end - d
    allowed = (targets > 0) & (d / np.maximum(targets, 1) <= maximum)
    return float(values[order][unique_end[allowed][-1]]) if allowed.any() else -1.0


def authorized_early(samples, state, series, hour):
    if hour not in (0, 6):
        raise ValueError("Only zero- and six-hour early measurements are authorized")
    records = {
        r["kind"]: r
        for r in samples
        if r["state"] == state
        and r["series"] == series
        and r["hour"] == hour
        and r["stage"] == "early"
    }
    if set(records) != {"raw", "pep.xml"}:
        raise ValueError("Incomplete early physical records")
    return records


def mapping(path):
    names = defaultdict(set)
    with gzip.open(path, "rt") as source:
        for line in source:
            accession, kind, value = line.rstrip("\n").split("\t")
            if kind == "Gene_Name":
                names[accession].add(value.upper())
    return {k: next(iter(v)) for k, v in names.items() if len(v) == 1}


def identifications(path, symbols, allowed=None):
    rank = []
    peptides = {}
    for _, spectrum in etree.iterparse(
        str(path), events=("end",), tag="{*}spectrum_query"
    ):
        hit = spectrum.find(".//{*}search_hit")
        if hit is None:
            continue
        targets = [hit.get("protein", "")] + [
            a.get("protein", "") for a in hit.findall("{*}alternative_protein")
        ]
        decoy = [s.startswith("DECOY_") for s in targets]
        expect = float(
            next(
                v.get("value")
                for v in hit.findall("{*}search_score")
                if v.get("name") == "expect"
            )
        )
        if not any(decoy) or all(decoy):
            rank.append((expect, all(decoy)))
        charge = int(spectrum.get("assumed_charge"))
        seq = hit.get("peptide", "")
        accessions = [
            s.split("|")[1].split("-")[0]
            for s in targets
            if s.startswith("sp|") and len(s.split("|")) >= 3
        ]
        genes = {symbols.get(s) for s in accessions}
        # Fixed carbamidomethyl C is the only supported modification in this
        # analysis. Do not mix oxidized or terminally modified peptide envelopes.
        mod = hit.find("{*}modification_info")
        ok_mod = mod is None or (
            not any(k.startswith(("mod_nterm", "mod_cterm")) for k in mod.attrib)
            and all(
                abs(float(a.get("mass")) - 160.03065) < 0.002
                for a in mod.findall("{*}mod_aminoacid_mass")
            )
        )
        if (
            len(genes) == 1
            and None not in genes
            and (allowed is None or next(iter(genes)) in allowed)
            and len(accessions) == len(targets) == int(hit.get("num_tot_proteins", "1"))
            and not any(decoy)
            and charge in (2, 3, 4)
            and re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+", seq)
            and ok_mod
        ):
            key = (next(iter(genes)), seq, charge)
            value = (
                expect,
                float(spectrum.get("retention_time_sec")),
                float(hit.get("calc_neutral_pep_mass")) / charge + 1.007276466621,
            )
            if key not in peptides or value < peptides[key]:
                peptides[key] = value
        spectrum.clear()
        while spectrum.getprevious() is not None:
            del spectrum.getparent()[0]
    cutoff = q_cutoff(*zip(*rank))
    accepted = sorted(
        (
            (t, m, z, g, s)
            for (g, s, z), (e, t, m) in peptides.items()
            if e <= min(0.01, cutoff)
        )
    )
    return accepted, cutoff


def integrate(rt, mz, charge, scans, window=15.0):
    """Trapezoid-integration of six local MS1 peak traces around each identified precursor."""
    areas = np.zeros((len(rt), 6))
    previous = np.zeros_like(areas)
    last = np.full(len(rt), np.nan)
    support = np.zeros(len(rt), int)
    targets = mz[:, None] + np.arange(6)[None, :] * 1.006276746 / charge[:, None]
    for stamp, masses, intensity in scans:
        a, b = np.searchsorted(rt, [stamp - window, stamp + window], side="left")
        if a == b or not len(masses):
            continue
        local = targets[a:b]
        # Riana's 15 ppm full-width integration window uses half-width 7.5 ppm.
        lower = np.searchsorted(masses, local * (1 - 7.5e-6), "left")
        upper = np.searchsorted(masses, local * (1 + 7.5e-6), "right")
        cum = np.r_[0.0, intensity.cumsum(dtype=float)]
        now = cum[upper] - cum[lower]
        prior = last[a:b]
        widths = np.where(np.isfinite(prior), stamp - prior, 0.0)
        if np.any(widths < 0):
            raise ValueError("Nonmonotone original acquisition time")
        areas[a:b] += (now + previous[a:b]) * widths[:, None] / 2
        support[a:b] += (now[:, 0] > 0) & (now[:, 1] > 0)
        previous[a:b] = now
        last[a:b] = stamp
    return areas, support


def convert_mzml(raw, mzml, converter, scratch=None):
    if mzml.exists():
        return
    scratch = Path(scratch) if scratch else None
    if scratch and (
        not scratch.is_dir() or shutil.disk_usage(scratch).free < 2 * raw.stat().st_size
    ):
        scratch = None
    # Thermo random-reads vendor RAW files. Stage only temporary bytes on the
    # optional second volume; the final file always commits atomically to the archive.
    with TemporaryDirectory(dir=scratch or mzml.parent) as work:
        work = Path(work)
        staged = raw
        if scratch:
            staged = work / raw.name
            shutil.copyfile(raw, staged)
            if (
                digest(staged)
                != raw.with_name(raw.name + ".sha256").read_text().strip()
            ):
                raise ValueError(
                    "Scratch copy differs from the original native acquisition"
                )
        subprocess.run(
            ["dotnet", str(converter), f"-i={staged}", f"-o={work}", "-f=1", "-L=1"],
            check=True,
        )
        generated = work / mzml.name
        if scratch:
            with TemporaryDirectory(dir=mzml.parent) as local:
                verified = Path(local) / mzml.name
                shutil.copyfile(generated, verified)
                if digest(verified) != digest(generated):
                    raise ValueError("Archive copy differs from the converted spectra")
                verified.replace(mzml)
        else:
            generated.replace(mzml)


def physical(
    root, state, series, hour, gene_path, converter, *, stage="early", study=None
):
    manifests = root / "registered_samples.json"
    frozen = (
        Path(__file__).resolve().parents[1]
        / "results/repeat_turnover_colorado_registration.json"
    )
    if digest(manifests) != digest(frozen):
        raise ValueError("Colorado acquisition registry changed")
    samples = json.loads(manifests.read_text())["samples"]
    if stage == "early":
        allowed = None
        records = authorized_early(samples, state, series, hour)
    else:
        from repeat_turnover_multichemistry_data import permitted_genes

        if hour != 24 or study is None:
            raise ValueError(
                "A frozen F27 early cohort is required for 24-hour measurement"
            )
        allowed = permitted_genes(
            study, "colorado" if state == "normal" else "colorado_diff", stage
        )
        records = {
            r["kind"]: r
            for r in samples
            if r["stage"] == "held"
            and r["state"] == state
            and r["series"] == series
            and r["hour"] == 24
        }
        if set(records) != {"raw", "pep.xml"}:
            raise ValueError("Incomplete 24-hour source")
    raw, psm = [
        root / "source" / state / records[k]["name"] for k in ("raw", "pep.xml")
    ]
    verified_source = {item: digest(item) for item in (raw, psm)}
    for item, fingerprint in verified_source.items():
        if fingerprint != item.with_name(item.name + ".sha256").read_text().strip():
            raise ValueError("Source measurement hash changed")
    folder = root / stage / state
    folder.mkdir(parents=True, exist_ok=True)
    spectra_folder = folder if stage == "early" else root / "sealed24_mzml" / state
    spectra_folder.mkdir(parents=True, exist_ok=True)
    mzml = spectra_folder / raw.with_suffix(".mzML").name
    convert_mzml(raw, mzml, converter, os.environ.get("VHCELL_COLORADO_SCRATCH"))
    peptides, cutoff = identifications(psm, mapping(gene_path), allowed)
    if peptides:
        rt, mz, z, g, s = map(np.asarray, zip(*peptides))
    else:
        rt, mz, z = np.array([]), np.array([]), np.array([], dtype=int)
        g, s = np.array([], dtype=str), np.array([], dtype=str)
    areas, support = integrate(rt, mz, z, surveys(mzml))
    accepted = (support >= 3) & (areas[:, 0] > 0) & (areas[:, 1] > 0)
    out = folder / f"hour{hour}_series{series}.npz"
    save_npz(
        out,
        {
            "gene": g[accepted],
            "sequence": s[accepted],
            "charge": z[accepted],
            "rt": rt[accepted],
            "mz": mz[accepted],
            "surveys": support[accepted],
            "areas": areas[accepted],
        },
    )
    save_json(
        out.with_suffix(".json"),
        {
            "native_raw_sha256": verified_source[raw],
            "native_search_sha256": verified_source[psm],
            "converter_sha256": digest(converter),
            "gene_map_sha256": digest(gene_path),
            "registered_sha256": digest(manifests),
            "output_sha256": digest(out),
            "psm_q_cutoff": cutoff,
            "candidate_peptidoform_charges": len(g),
            "measured_peptidoform_charges": int(accepted.sum()),
            "measured_genes": len(set(g[accepted])),
        },
    )


def paired_peptides(baseline, timed, exchange):
    """Match the same precursor charge and backbone across independent baseline and timed samples."""
    key = lambda source: list(
        zip(
            source["gene"].tolist(),
            source["sequence"].tolist(),
            source["charge"].tolist(),
        )
    )
    zero_keys, time_keys = key(baseline), key(timed)
    index = {name: i for i, name in enumerate(zero_keys)}
    if len(index) != len(zero_keys) or len(set(time_keys)) != len(time_keys):
        raise ValueError("Duplicated quantified precursor in a physical acquisition")
    cols = {
        "gene": [],
        "sequence": [],
        "charge": [],
        "old": [],
        "baseline_m0": [],
        "timed_m0": [],
        "baseline_intensity": [],
        "timed_intensity": [],
        "baseline_surveys": [],
        "timed_surveys": [],
    }
    # NpzFile inflates an entire compressed member on every lookup.
    baseline_areas, timed_areas = baseline["areas"], timed["areas"]
    baseline_surveys, timed_surveys = baseline["surveys"], timed["surveys"]
    for i, (gene, seq, z) in enumerate(time_keys):
        if (gene, seq, z) not in index:
            continue
        pos = index[(gene, seq, z)]
        baseline_intensity = baseline_areas[pos].sum()
        timed_intensity = timed_areas[i].sum()
        a_zero = baseline_areas[pos, 0] / baseline_intensity
        a_t = timed_areas[i, 0] / timed_intensity
        old = direct_old_fraction(a_t, a_zero, sum(exchange[a] for a in seq))
        if not np.isfinite(old):
            continue
        values = (
            gene,
            seq,
            z,
            old,
            a_zero,
            a_t,
            baseline_intensity,
            timed_intensity,
            baseline_surveys[pos],
            timed_surveys[i],
        )
        for k, v in zip(cols, values):
            cols[k].append(v)
    return {k: np.asarray(v) for k, v in cols.items()}


def published_sites(source, column="iPSC"):
    from openpyxl import load_workbook

    book = load_workbook(source, read_only=True, data_only=True)
    table = book["Table S1"].values
    header = next(table)
    scale_index = header.index(column)
    exchange = {
        a[0]: float(a[scale_index])
        for a in table
        if a[0] and a[scale_index] is not None
    }
    if set(exchange) != set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("Incomplete independent mixture calibration")
    book.close()
    return exchange


def assemble_early(root, state):
    return assemble(root, state, "early", 6)


def assemble(root, state, stage, hour, study=None):
    if (stage == "early" and hour != 6) or (
        stage != "early" and (hour != 24 or study is None)
    ):
        raise ValueError("Invalid source stage and time")
    allowed = None
    if stage != "early":
        from repeat_turnover_multichemistry_data import permitted_genes

        allowed = permitted_genes(
            study, "colorado" if state == "normal" else "colorado_diff", stage
        )
    import pandas as pd

    source = root / "source/S1_hiPSC_sites.xlsx"
    exchange = published_sites(source)
    by_series = []
    for series in (1, 2):
        folder = root / stage / state
        with (
            np.load(root / "early" / state / f"hour0_series{series}.npz") as baseline,
            np.load(folder / f"hour{hour}_series{series}.npz") as timed,
        ):
            if allowed is not None and not set(timed["gene"]) <= allowed:
                raise ValueError(
                    "Native peptide measurement contains an unauthorized gene"
                )
            numeric = paired_peptides(baseline, timed, exchange)
        out = folder / f"paired_{hour}h_series{series}.npz"
        save_npz(out, numeric)
        # One backbone counts once even when several precursor charges were measured.
        matched = pd.DataFrame(numeric).groupby(["gene", "sequence"]).old.median()
        by_series.append(matched.groupby(level="gene").agg(["size", "median"]))
    ids = np.array(sorted(set.union(*(set(series.index) for series in by_series))))
    counts = np.column_stack([d["size"].reindex(ids, fill_value=0) for d in by_series])
    raw = np.column_stack([d["median"].reindex(ids) for d in by_series])
    out = root / f"{state}_{stage}.npz"
    save_npz(
        out,
        {
            "ids": ids,
            "gene": ids,
            "hours": np.full(len(ids), hour),
            "physical": np.array(["series1", "series2"]),
            "peptides": counts,
            "old_unbounded": raw,
            "old": np.clip(raw, 0, 1),
            "core": (counts >= 2).any(1),
        },
    )
    save_json(
        out.with_suffix(".json"),
        {
            "study": "JPST003556",
            "physical_state": state,
            "genes": len(ids),
            "genes_at_least_two_distinct_peptides_in_a_series": int(
                (counts >= 2).any(1).sum()
            ),
            "two_series_with_two_peptides": int((counts >= 2).all(1).sum()),
            "gene_series_observations_with_unbounded_fraction_outside_zero_one": int(
                ((raw < 0) | (raw > 1)).sum()
            ),
            "physical_gene_series_measurements": int(np.isfinite(raw).sum()),
            "calibration_sha256": digest(source),
            "forecast_input_sha256": digest(out),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("state", choices=["normal", "differentiate"])
    cli.add_argument("series", type=int, choices=[1, 2])
    cli.add_argument("hour", type=int, choices=[0, 6])
    cli.add_argument("gene_map", type=Path)
    cli.add_argument("converter", type=Path)
    args = cli.parse_args()
    physical(
        args.root, args.state, args.series, args.hour, args.gene_map, args.converter
    )
