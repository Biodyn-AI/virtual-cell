"""Separate early and authorized 24-hour measurements in two human pulse-proteomics studies."""

import argparse
import csv
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.SeqIO.FastaIO import SimpleFastaParser
from repeat_turnover_6to7_data import role
from repeat_turnover_babraham_dia import unique_backbones
from repeat_turnover_external_data import digest
from repeat_turnover_nagoya_source import isotope_key
from repeat_turnover_perturbation_abundance import pool_features
from repeat_turnover_perturbation_abundance_external import early_fields
from repeat_turnover_perturbation_mass_balance import old_slopes
from repeat_turnover_perturbation_projection import (
    ARMS,
    META,
    annotations,
    columns,
    sequence_key,
)
from repeat_turnover_sparse_source import save_json, save_npz

F48 = "2026-12-07-repeat-turnover-perturbation-external"
PROSPECTS = "2026-12-07-repeat-turnover-prospects"
HOURS = {"zurich": (4, 8), "dundee": (3, 6)}
STRICT = 0.00000218972


def zurich_registry(path):
    assignments = {}
    for line in path.read_text().splitlines():
        if "\tSWATH-MS-ProteinTurnover:" not in line:
            continue
        fname, annotation = line.split("\t", 1)
        matched = re.fullmatch(
            r"SWATH-MS-ProteinTurnover:\s*(T[12](?:N|DS))_rep([123])_(\d+)hr",
            annotation,
        )
        if (
            not matched
            or matched[1] not in ("T2N", "T1DS")
            or fname.lower() in assignments
        ):
            raise ValueError("Ambiguous native SWATH time or condition")
        assignments[fname.lower()] = (
            int(matched[1] == "T1DS"),
            int(matched[2]) - 1,
            int(matched[3]),
        )
    expected = {
        (a, r, h) for a in range(2) for r in range(3) for h in (0, 1, 4, 8, 14, 24)
    }
    if set(assignments.values()) != expected or len(assignments) != len(expected):
        raise ValueError("Expected 36 separate SWATH acquisitions")
    return assignments


def zurich_peaks(rows, header, registry, hours, permitted, accession):
    ix = {
        c: header.index(c)
        for c in (
            "filename",
            "ProteinName",
            "Sequence",
            "decoy",
            "peak_group_rank",
            "m_score",
            "Intensity",
            "FullPeptideName",
            "Charge",
            "peptide_group_label",
        )
    }
    for row in rows:
        native = row[ix["filename"]].rsplit("/", 1)[-1].split(".")[0].lower()
        if native not in registry:
            raise ValueError("Unknown physical SWATH acquisition")
        arm, rep, hour = registry[native]
        if hour not in hours:
            continue
        proteins = row[ix["ProteinName"]].split("/")
        if not proteins[0].isdigit() or int(proteins[0]) != len(proteins) - 1:
            continue
        genes = {accession.get(p.split("-")[0]) for p in proteins[1:]}
        if len(genes) != 1 or None in genes:
            continue
        gene = next(iter(genes))
        # Gate the gene and actual time before reading detection scores or intensities.
        if permitted is not None and gene not in permitted:
            continue
        if row[ix["decoy"]] != "0" or row[ix["peak_group_rank"]] != "1":
            continue
        try:
            q, velocity = float(row[ix["m_score"]]), float(row[ix["Intensity"]])
        except ValueError:
            continue
        if not 0 <= q <= 0.01 or not np.isfinite(velocity) or velocity <= 0:
            continue
        seq = row[ix["Sequence"]].upper()
        pair = isotope_key(row[ix["FullPeptideName"]], seq)
        if pair is None:
            continue
        mod, isotope = pair
        if row[ix["peptide_group_label"]].lower().endswith("heavy") != (
            isotope == "heavy"
        ):
            raise ValueError("Library channel and isotope modification disagree")
        yield (arm, rep, hour, gene, seq, mod, row[ix["Charge"]], isotope, velocity, q)


def zurich_measure(root, hours, permitted):
    archive = root.parent / PROSPECTS / "PXD004880"
    source = json.loads((archive / "native_source.json").read_text())
    raw = archive / "sealed_native" / source["file"]
    registry_file = archive / "SampleInformation_201608upload.txt"
    if (
        digest(raw) != source["sha256"]
        or digest(registry_file) != source["physical_registry"]
    ):
        raise ValueError("Unverified Zürich deposited features or sample labels")
    fasta = (
        root.parent
        / "2026-12-07-repeat-turnover-babraham/source/UP000005640_reviewed.fasta"
    )
    if (
        digest(fasta)
        != json.loads(fasta.with_suffix(".json").read_text())["uncompressed_sha256"]
    ):
        raise ValueError("Human reference sequence set changed")
    accession = {}
    with fasta.open() as f:
        for record, _ in SimpleFastaParser(f):
            g = re.search(r"\bGN=(\S+)", record)
            if g:
                accession[record.split()[0].split("|")[1]] = g[1].upper()
    registry = zurich_registry(registry_file)
    fieldnames = [
        "arm",
        "rep",
        "hour",
        "gene",
        "sequence",
        "mod",
        "charge",
        "isotope",
        "signal",
        "q",
    ]
    frames = []
    with tempfile.TemporaryDirectory(
        dir=root / "checks", prefix="direct-early-soft-"
    ) as work:
        paths = {
            (a, r, h): Path(work) / f"{a}_{r}_{h}.tsv"
            for a in range(2)
            for r in range(3)
            for h in hours
        }
        files = {k: p.open("w") for k, p in paths.items()}
        try:
            with raw.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream, delimiter="\t")
                header = next(reader)
                for record in zurich_peaks(
                    reader, header, registry, set(hours), permitted, accession
                ):
                    print(*record, sep="\t", file=files[record[:3]])
        finally:
            for f in files.values():
                f.close()
        for (arm, rep, h), p in paths.items():
            if p.stat().st_size == 0:
                continue
            tab = pd.read_csv(
                p, sep="\t", names=fieldnames, dtype={"sequence": str, "gene": str}
            )
            cells = (
                tab.groupby(["gene", "sequence", "mod", "charge", "isotope"])[
                    ["signal", "q"]
                ]
                .median()
                .unstack()
            )
            if not {("signal", "light"), ("signal", "heavy")} <= set(cells.columns):
                continue
            both = cells.dropna(subset=[("signal", "light"), ("signal", "heavy")])
            o, n = both["signal"]["light"], both["signal"]["heavy"]
            matched = pd.DataFrame(
                {
                    "light": o,
                    "heavy": n,
                    "old": o / (o + n),
                    "strict": both["q"].max(axis=1) <= STRICT,
                }
            ).reset_index()
            frame = matched.groupby(["gene", "sequence"], as_index=False).agg(
                light=("light", "median"),
                heavy=("heavy", "median"),
                old=("old", "median"),
                strict=("strict", "any"),
            )
            frames.append(frame.assign(arm=arm, rep=rep, hour=h))
    if not frames:
        raise ValueError("No direct Zurich light/heavy peptide measurements")
    combined = pd.concat(frames, ignore_index=True)
    observed = (
        combined[["gene", "sequence"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    unique = unique_backbones(list(observed), fasta)
    allowed = {(g, s.replace("I", "L")) for g, s in unique}
    combined["sequence"] = combined.sequence.str.replace("I", "L")
    ok = [v in allowed for v in zip(combined.gene, combined.sequence, strict=True)]
    return (
        combined[ok]
        .groupby(["gene", "sequence", "arm", "rep", "hour"], as_index=False)
        .agg(
            light=("light", "median"),
            heavy=("heavy", "median"),
            old=("old", "median"),
            strict=("strict", "any"),
        )
    )


def dundee_measure(root, hours, permitted):
    original = root.parent / F48
    raw = original / "source/dundee_peptides.txt"
    if (
        digest(raw)
        != json.loads((original / "source/dundee_peptides_source.json").read_text())[
            "sha256"
        ]
    ):
        raise ValueError("Unverified original Dundee peptide deposit")
    fasta = (
        root.parent
        / "2026-12-07-repeat-turnover-babraham/source/UP000005640_reviewed.fasta"
    )
    mapping, accessions = annotations(original, "dundee", raw, fasta)
    previous = csv.field_size_limit()
    records = []
    try:
        csv.field_size_limit(max(previous, raw.stat().st_size))
        with raw.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter="\t")
            header = next(reader)
            ix = {k: header.index(k) for k in META}
            pairs = {}
            for hour in hours:
                _, arms = columns(original, "dundee", hour)
                for a, arm in enumerate(ARMS["dundee"]):
                    pairs[a, hour] = early_fields(header, arms[arm], "M")
            for row in reader:
                key = sequence_key(row, ix, accessions)
                if key not in mapping:
                    continue
                g, s = mapping[key]
                if permitted is not None and g not in permitted:
                    continue
                for (a, h), col in pairs.items():
                    for r, (ratio, old, new) in enumerate(col):
                        try:
                            quant = float(row[ratio])
                        except ValueError:
                            continue
                        if not np.isfinite(quant) or quant <= 0:
                            continue
                        # The protein fraction remains eligible when a deposited intensity
                        # is missing, as it does in the independently frozen original protocol.
                        try:
                            o, n = float(row[old]), float(row[new])
                        except ValueError:
                            o, n = np.nan, np.nan
                        if not np.isfinite(o + n) or min(o, n) <= 0:
                            o, n = np.nan, np.nan
                        records.append(
                            (g, s.replace("I", "L"), a, r, h, o, n, 1 / (1 + quant))
                        )
    finally:
        csv.field_size_limit(previous)
    tab = pd.DataFrame(
        records,
        columns=["gene", "sequence", "arm", "rep", "hour", "light", "heavy", "old"],
    )
    return tab.groupby(["gene", "sequence", "arm", "rep", "hour"], as_index=False)[
        ["light", "heavy", "old"]
    ].median()


def protein_axes(frame, hours, ids=None):
    observed = frame.groupby(["gene", "hour", "arm", "rep"]).old.agg(["size", "median"])
    genes = sorted(frame.gene.unique()) if ids is None else list(ids)
    cols = pd.MultiIndex.from_product([hours, range(2), range(3)])
    support = (
        observed["size"]
        .unstack(["hour", "arm", "rep"])
        .reindex(index=genes, columns=cols)
        .fillna(0)
        .to_numpy(int)
    )
    quant = (
        observed["median"]
        .unstack(["hour", "arm", "rep"])
        .reindex(index=genes, columns=cols)
        .to_numpy()
    )
    shape = (len(genes), len(hours), 2, 3)
    y = np.where(support >= 2, quant, np.nan).reshape(shape)
    eligible = (
        np.isfinite(y).any(3).all((1, 2))
        if ids is None
        else np.ones(len(genes), dtype=bool)
    )
    return np.array(genes)[eligible], y[eligible], support.reshape(shape)[eligible]


def project(root, site, stage):
    archive = root.parent / PROSPECTS / "PXD004880"
    reader = zurich_measure if site == "zurich" else dundee_measure
    early = root / (site + "_early.npz")
    if stage == "early":
        if (root / "release.json").exists():
            raise ValueError("New enrollment after external release")
        times = HOURS[site]
        measured = reader(root, times, None)
        ids, physical, counts = protein_axes(measured, times)
        poolrows = measured.dropna(subset=["light", "heavy"])
        abundance, fields, loading = pool_features(
            poolrows[poolrows.hour == times[1]], ids
        )
        slopes, raw, support, offsets = old_slopes(poolrows, ids, times)
        save_npz(
            early,
            {
                "ids": ids,
                "anchor": np.array([role(g) for g in ids]),
                "physical": physical,
                "count": counts,
                "abundance": abundance,
                "abundance_fields": np.array(fields),
                "slopes": slopes,
                "raw_slopes": raw,
                "slope_support": support,
            },
        )
        info = {
            "family": 55,
            "site": site,
            "times_h": list(times),
            "eligible": len(ids),
            "physical": 3,
            "arm_order": ["T2N", "T1DS"] if site == "zurich" else ["vehicle", "OHT"],
            "backbone_measurements": len(measured),
            "intensity_backbone_measurements": len(poolrows),
            "both_arms_with_two_old_backbones": int(
                np.isfinite(slopes).all(axis=1).sum()
            ),
            "loading_offsets": loading,
            "old_slope_loading_offsets": offsets,
            "input_sha256": digest(early),
        }
        if site == "zurich":
            eligible_strict, _, _ = protein_axes(measured[measured.strict], times)
            info.update(
                author_strict_dual_channel_eligible=len(eligible_strict),
                native_source=digest(archive / "native_source.json"),
            )
        else:
            info["native_source"] = digest(
                root.parent / F48 / "source/dundee_peptides_source.json"
            )
        save_json(root / (site + "_early.json"), info)
        print(
            site, stage, len(ids), info["both_arms_with_two_old_backbones"], flush=True
        )
        return
    if stage == "truth":
        from repeat_turnover_landmark_score import verify_release
        from repeat_turnover_perturbation_external_score import (
            verify_release as previous_release,
        )

        verify_release(root)
        previous_release(root.parent / F48)
    if stage == "local" and (root / "release.json").exists():
        raise ValueError("Local calibration after final release")
    if (
        digest(early)
        != json.loads(early.with_suffix(".json").read_text())["input_sha256"]
    ):
        raise ValueError("Early source changed")
    with np.load(early) as z:
        ids = z["ids"]
        rolemask = z["anchor"]
    use = rolemask if stage == "local" else ~rolemask
    frame = reader(root, [24], set(ids[use]))
    _, values, counts = protein_axes(frame, [24], ids)
    y = values[:, 0]
    if np.isfinite(y[~use]).any():
        raise ValueError("Native role mask failed")
    out = root / (site + "_" + stage + ".npz")
    save_npz(
        out, {"ids": ids, "anchor": rolemask, "physical": y, "count": counts[:, 0]}
    )
    save_json(
        out.with_suffix(".json"),
        {
            "family": 55,
            "sha256": digest(out),
            "early_sha256": digest(early),
            "usable": int(np.isfinite(y).any(2).all(1).sum()),
            "source_roles": stage,
        },
    )
    print(site, stage, int(np.isfinite(y).any(2).all(1).sum()), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=HOURS)
    cli.add_argument("stage", choices=("early", "local", "truth"))
    args = cli.parse_args()
    project(args.root, args.site, args.stage)
