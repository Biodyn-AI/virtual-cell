"""Link quantitative MYC rows to retained RAW reporter vectors and independent sequence searches."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np

from audit_myc_ms2_interference import checked
from extract_myc_raw_spectra import PROTON, ISOTOPE, mass_match, peptide_mass, target_masses
from score_myc_raw_spectra import (
    competition,
    sequence_competition,
    read_comet,
    is_decoy,
    isotope_share,
    flank_shares,
    protein_ids,
)

THRESHOLDS = (1e-6, 1e-5, 1e-3)


def discrepancies(raw, published, occupied):
    positive = np.isfinite(published) & (published > 0)
    scaling = positive & occupied
    valid = (raw[:, positive] > 0).all(axis=1)
    scale = np.full(len(raw), np.nan)
    errors = np.full(len(raw), np.inf)
    if valid.any():
        scale[valid] = np.median(published[scaling] / raw[valid][:, scaling], axis=1)
        scaled = scale[valid, None] * raw[valid][:, positive] / published[positive]
        errors[valid] = np.max(np.abs(scaled - 1.0), axis=1)
    return errors, scale


def compatible_precursors(mz, charge, sequence):
    matches = []
    for z in ([charge] if charge else range(2, 7)):
        observed = (mz - PROTON) * z
        for ox in range(min(2, sequence.count("M")) + 1):
            for ph in range(min(2 - ox, sum(sequence.count(aa) for aa in "STY")) + 1):
                neutral = peptide_mass(sequence) + ox * 15.994915 + ph * 79.966331
                for isotope in range(3):
                    expected = neutral + isotope * ISOTOPE
                    error = (observed - expected) / observed * 1e6
                    if abs(error) <= 35:
                        matches.append(
                            dict(
                                charge=z,
                                oxidations=ox,
                                phosphates=ph,
                                isotope=isotope,
                                neutral=neutral,
                                ppm=error,
                            )
                        )
    return sorted(matches, key=lambda match: abs(match["ppm"]))


def calibrate(directories):
    ids = {}
    winners = []
    for fraction, directory in directories.items():
        for scan, row in read_comet(directory / "selected.txt").items():
            ids[(fraction, scan)] = row
            winners.append((row["plain_peptide"], float(row["e-value"]), is_decoy(row)))
    scores = competition((score, decoy) for _, score, decoy in winners)
    sequences, peptide_scores = sequence_competition(winners)
    return ids, scores, sequences, peptide_scores


def search_identity(calibrated, key, expected):
    ids, scores, sequences, peptide_scores = calibrated
    if key not in ids:
        return None
    r = ids[key]
    seq = r["plain_peptide"].replace("I", "L")
    best, decoy = sequences[seq]
    sq = scores[float(r["e-value"])]
    pq = 1.0 if decoy else peptide_scores[best]
    proteins = protein_ids(r)
    passed = (
        not is_decoy(r)
        and sq <= 0.01
        and pq <= 0.01
        and int(r["ions_matched"]) >= 4
        and int(r["protein_count"]) == 1
        and proteins == {"sp|P01106|MYC_HUMAN"}
        and seq == expected.replace("I", "L")
    )
    return dict(
        sequence=r["plain_peptide"],
        modified=r["modified_peptide"],
        proteins=sorted(proteins),
        matched_ions=int(r["ions_matched"]),
        spectrum_q=sq,
        peptide_q=pq,
        independent_panel_identification=passed,
    )


def source_rows(metadata, matrix, assay):
    mapping = list(
        csv.DictReader(
            checked(metadata, assay["files"]["channel"]["sha256"]).decode().splitlines(), delimiter="\t"
        )
    )
    labels = [r["channel"] for r in mapping]
    occupied = np.array([r["sample_name"] != "empty" for r in mapping])
    table = list(
        csv.DictReader(
            checked(matrix, assay["files"]["peptides"]["sha256"]).decode().splitlines(), delimiter="\t"
        )
    )
    rows = {
        r["Peptide"]: np.array([float(r[m["sample"]]) if r[m["sample"]] != "NA" else np.nan for m in mapping])
        for r in table
        if r["ProteinID"] == "P01106"
    }
    if set(rows) != {r["sequence"] for r in assay["peptides"]} or len(labels) != 18 or occupied.sum() != 12:
        raise ValueError("Changed deposited peptide or channel panel")
    return labels, occupied, rows


def audit(root, fractions, metadata, matrix):
    assay = json.loads(
        checked(
            Path(__file__).resolve().parents[1] / "results/myc_mclean_tmt_24h.json",
            "b571ed586ba15d70fe2a553beac86bbb0db5b8bd8810939ef04bf22b30ace3b8",
        )
    )
    labels, occupied, published = source_rows(metadata, matrix, assay)
    branches = {
        name: {n: directory / f"fraction{n}" for n in fractions}
        for name, directory in (("primary", root), ("cleavage", root / "cleavage"))
    }
    searches = {name: calibrate(dirs) for name, dirs in branches.items()}
    records = {
        seq: dict(
            finite_occupied=int((np.isfinite(ref) & occupied).sum()),
            finite_empty=int((np.isfinite(ref) & ~occupied).sum()),
            minimum_error=None,
            minimum_mass_compatible_error=None,
            matching_spectra=[],
            threshold_counts={str(t): {"total": 0, "mass_compatible": 0} for t in THRESHOLDS},
            shuffled_counts={str(t): {"total": 0, "mass_compatible": 0} for t in THRESHOLDS},
        )
        for seq, ref in published.items()
    }
    denominators = {}
    for fraction in fractions:
        merged = {}
        for dirs in branches.values():
            with gzip.open(dirs[fraction] / "reporter-scans.jsonl.gz", "rt") as f:
                for obs in map(json.loads, f):
                    scan = obs["scan"]
                    if scan in merged and merged[scan]["reporters"] != obs["reporters"]:
                        raise ValueError("Repeated spectrum has unequal reporter vectors")
                    merged[scan] = obs
        scans = list(merged.values())
        denominators[str(fraction)] = len(scans)
        raw = np.array([[obs["reporters"][ch] for ch in labels] for obs in scans])
        for seq, ref in published.items():
            res = records[seq]
            masses = target_masses([seq])
            compatible = np.array(
                [
                    any(
                        mass_match(r["reported_mz"], z, masses)
                        for z in ([r["charge"]] if r["charge"] else range(2, 7))
                    )
                    for r in scans
                ]
            )
            for shift in range(12):
                channels = np.arange(18)
                channels[occupied] = np.roll(channels[occupied], shift)
                errors, scales = discrepancies(raw[:, channels], ref, occupied)
                counts = res["shuffled_counts" if shift else "threshold_counts"]
                for t in THRESHOLDS:
                    hit = errors <= t
                    counts[str(t)]["total"] += int(hit.sum())
                    counts[str(t)]["mass_compatible"] += int((hit & compatible).sum())
                if shift:
                    continue
                for name, group in (
                    ("minimum_error", np.isfinite(errors)),
                    ("minimum_mass_compatible_error", np.isfinite(errors) & compatible),
                ):
                    if group.any():
                        best = float(errors[group].min())
                        res[name] = best if res[name] is None else min(best, res[name])
                for i in np.flatnonzero(errors <= 1e-5):
                    obs = scans[i]
                    key = (fraction, obs["scan"])
                    prec = compatible_precursors(obs["reported_mz"], obs["charge"], seq)
                    for candidate in prec:
                        candidate["conditional_isotope_share"] = {
                            str(ppm): isotope_share(
                                obs["parent_peaks"],
                                candidate["neutral"],
                                candidate["charge"],
                                obs["isolation_center"],
                                obs["lower"],
                                obs["upper"],
                                ppm,
                            )
                            for ppm in (5, 10, 15)
                        }
                    for candidate in prec:
                        candidate["conditional_flank_shares"] = flank_shares(
                            obs, candidate["neutral"], candidate["charge"]
                        )
                    res["matching_spectra"].append(
                        dict(
                            fraction=fraction,
                            scan=obs["scan"],
                            scale=float(scales[i]),
                            max_relative_error=float(errors[i]),
                            mass_compatible=bool(compatible[i]),
                            precursor_hypotheses=prec,
                            reported_mz=obs["reported_mz"],
                            charge=obs["charge"],
                            raw_reporters=obs["reporters"],
                            raw_reporters_where_source_missing={
                                ch: obs["reporters"][ch] for ch, v in zip(labels, ref) if not np.isfinite(v)
                            },
                            comet={name: search_identity(cal, key, seq) for name, cal in searches.items()},
                        )
                    )
    return dict(
        source_matrix_sha256=assay["files"]["peptides"]["sha256"],
        observed_discovery_example="LISEEDLLR",
        followup_peptides=8,
        source_protein_number_PSM=assay["protein"]["NumberPSM"],
        fractions=fractions,
        unique_retained_spectra_by_fraction=denominators,
        permuted_occupied_channel_maps=11,
        peptides=records,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "metadata", "matrix", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--fractions", type=int, nargs="+", default=list(range(1, 25)))
    args = cli.parse_args()
    if len(set(args.fractions)) != len(args.fractions) or any(n < 1 or n > 24 for n in args.fractions):
        cli.error("Invalid fractions")
    receipt = audit(args.root, sorted(args.fractions), args.metadata, args.matrix)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
