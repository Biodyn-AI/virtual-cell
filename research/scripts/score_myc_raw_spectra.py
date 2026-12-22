"""Apply concatenated target-decoy competition and audit linked reporter/MS1 measurements."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
from statistics import median

from extract_myc_raw_spectra import PROTON, ISOTOPE


def competition(winners):
    """Monotone q-values with a unit decoy pseudocount and equal-score grouping."""
    groups = defaultdict(lambda: [0, 0])
    for expectation, decoy in winners:
        groups[expectation][int(decoy)] += 1
    targets = decoys = 0
    rates = {}
    for score, (nt, nd) in sorted(groups.items()):
        targets += nt
        decoys += nd
        rates[score] = min(1.0, (decoys + 1) / max(targets, 1))
    best = 1.0
    for score in reversed(rates):
        best = min(best, rates[score])
        rates[score] = best
    return rates


def isotope_share(peaks, neutral, charge, center, lower, upper, ppm=10):
    mono = neutral / charge + PROTON
    local = [(mz, signal) for mz, signal in peaks if center - lower <= mz <= center + upper]
    total = sum(signal for _, signal in local)
    if not total:
        return None
    assigned = 0.0
    for mz, signal in local:
        k = round((mz - mono) * charge / ISOTOPE)
        expected = mono + k * ISOTOPE / charge
        if k >= 0 and abs(mz - expected) <= expected * ppm * 1e-6:
            assigned += signal
    return assigned / total


def flank_shares(obs, neutral, charge):
    """Bound local spectral crowding under the recorded and widened rectangular windows."""
    return {
        str(flank): {
            str(ppm): isotope_share(
                obs["parent_peaks"],
                neutral,
                charge,
                obs["isolation_center"],
                obs["lower"] + flank,
                obs["upper"] + flank,
                ppm,
            )
            for ppm in (5, 10, 15)
        }
        for flank in (0, 0.05, 0.1)
    }


def read_comet(path):
    with path.open() as f:
        first = f.readline()
        if not first.startswith("Comet"):
            f.seek(0)
        reader = csv.DictReader(f, delimiter="\t")
        output = {}
        for row in reader:
            scan = int(row["scan"])
            if scan in output:
                # With multiple charge hypotheses, retain the lower expectation
                # and reject equally scored but sequence-discordant assignments.
                other = output[scan]
                new, old = float(row["e-value"]), float(other["e-value"])
                if new > old:
                    continue
                if new == old and (other.get("ambiguous") or row["plain_peptide"] != other["plain_peptide"]):
                    row = dict(row, ambiguous="true")
            output[scan] = row
    return output


def protein_ids(row):
    return {p.strip() for p in re.split(r"[,;]", row["protein"]) if p.strip()}


def panel_identity(sequence, panel):
    matches = [p for p in panel if p.replace("I", "L") == sequence.replace("I", "L")]
    if len(matches) > 1:
        raise ValueError("Ambiguous isoleucine/leucine panel")
    return matches[0] if matches else None


def is_decoy(row):
    return bool(row.get("ambiguous") or any(p.startswith("rev_") for p in protein_ids(row)))


def sequence_competition(records):
    """Rank each distinct I/L-equivalent sequence once at its strongest score."""
    winners = {}
    directions = defaultdict(set)
    for sequence, expectation, decoy in records:
        sequence = sequence.replace("I", "L")
        directions[sequence].add(decoy)
        winners[sequence] = min(expectation, winners.get(sequence, expectation))
    by_sequence = {sequence: (score, True in directions[sequence]) for sequence, score in winners.items()}
    return by_sequence, competition(by_sequence.values())


def pooled_summary(rows):
    summary = {"spectra": len(rows), "fractions": sorted({row["fraction"] for row in rows})}
    for time in ("1h", "24h"):
        by_peptide = defaultdict(list)
        matched = []
        for row in rows:
            ratio = row["raw_egf_pbs"][time]
            if ratio is not None:
                by_peptide[row["peptide"].replace("I", "L")].append(ratio)
                matched.append(ratio)
        medians = [median(ratios) for ratios in by_peptide.values()]
        summary[time] = dict(
            spectra=len(matched),
            peptides=len(medians),
            median_spectrum_ratio=median(matched) if matched else None,
            median_peptide_ratio=median(medians) if medians else None,
        )
    shares = [
        row["parent_isotope_share"]["10"] for row in rows if row["parent_isotope_share"]["10"] is not None
    ]
    summary["median_estimated_isotope_share"] = median(shares) if shares else None
    return summary


def contains_myc(row):
    return any(protein.split("|")[:2] == ["sp", "P01106"] for protein in row["proteins"])


def control_loading(rows):
    """Estimate a sample-wide contrast with equal weighting of control proteins."""
    output = {}
    for time in ("1h", "24h"):
        peptides = defaultdict(list)
        for row in rows:
            if (
                not row["control"]
                or row["MYC"]
                or contains_myc(row)
                or row["peptide_q"] > 0.01
                or row["database_protein_count"] != 1
                or len(row["proteins"]) != 1
            ):
                continue
            ratio = row["raw_egf_pbs"][time]
            if ratio is not None:
                peptides[(row["proteins"][0], row["peptide"].replace("I", "L"))].append(ratio)
        proteins = defaultdict(list)
        for (protein, _), values in peptides.items():
            proteins[protein].append(median(values))
        output[time] = dict(
            proteins=len(proteins),
            peptides=len(peptides),
            spectra=sum(map(len, peptides.values())),
            median=median([median(v) for v in proteins.values()]) if proteins else None,
        )
    return output


def audit(folder, panel, pooled_q=None, calibration_rows=None, random_only=False):
    spectra = {x["scan"]: x for x in map(json.loads, gzip.open(folder / "reporter-scans.jsonl.gz", "rt"))}
    ids = read_comet(folder / "selected.txt")
    if not ids.keys() <= spectra.keys():
        raise ValueError("Comet assignment cannot be linked to selected RAW scan")
    if random_only:
        ids = {i: r for i, r in ids.items() if spectra[i]["random_control"]}
    decoy = {i: bool(is_decoy(r)) for i, r in ids.items()}
    quantiles = (
        pooled_q
        if pooled_q is not None
        else competition([(float(r["e-value"]), decoy[i]) for i, r in ids.items()])
    )
    rows = []
    for scan, r in ids.items():
        obs = spectra[scan]
        proteins = protein_ids(r)
        q = quantiles[float(r["e-value"])]
        if q > 0.01 or decoy[scan] or r.get("ambiguous") or int(r["ions_matched"]) < 4:
            continue
        seq = r["plain_peptide"]
        panel_name = panel_identity(seq, panel)
        target = (
            panel_name is not None
            and int(r["protein_count"]) == 1
            and len(proteins) == 1
            and next(iter(proteins)).split("|")[:2] == ["sp", "P01106"]
        )
        amounts = obs["reporters"]
        folds = {}
        for time, e, v in [("1h", "128N", "126"), ("24h", "133C", "131N")]:
            folds[time] = amounts[e] / amounts[v] if amounts[v] > 0 and amounts[e] > 0 else None
        shares = {
            str(ppm): isotope_share(
                obs["parent_peaks"],
                float(r["calc_neutral_mass"]),
                int(r["charge"]),
                obs["isolation_center"],
                obs["lower"],
                obs["upper"],
                ppm,
            )
            for ppm in (5, 10, 15)
        }
        rows.append(
            dict(
                scan=scan,
                peptide=seq,
                panel_sequence=panel_name,
                modified=r["modified_peptide"],
                proteins=sorted(proteins),
                database_protein_count=int(r["protein_count"]),
                q=q,
                expectation=float(r["e-value"]),
                matched_ions=int(r["ions_matched"]),
                MYC=target,
                mass_selected=obs["candidate_mass"],
                control=obs["random_control"],
                calculated_neutral=float(r["calc_neutral_mass"]),
                charge=int(r["charge"]),
                parent_ref=obs["parent_ref"],
                parent_isotope_share=shares,
                raw_egf_pbs=folds,
                raw_reporters=amounts,
            )
        )
        if calibration_rows is not None and target:
            rows[-1]["parent_share_by_extra_window_mz"] = flank_shares(
                obs, float(r["calc_neutral_mass"]), int(r["charge"])
            )

    def summary(selected):
        q = [r["raw_egf_pbs"]["24h"] for r in selected if r["raw_egf_pbs"]["24h"] is not None]
        s = [r["parent_isotope_share"]["10"] for r in selected if r["parent_isotope_share"]["10"] is not None]
        return {
            "psms": len(selected),
            "peptides": len({r["peptide"] for r in selected}),
            "valid_24h": len(q),
            "median_raw_24h": median(q) if q else None,
            "linked_purity_estimates": len(s),
            "median_isotope_share": median(s) if s else None,
        }

    myc = [r for r in rows if r["MYC"]]
    counts = json.loads((folder / "scan-counts.json").read_bytes())
    accepted_decoys = Counter(
        "mass_selected" if spectra[i]["candidate_mass"] else "random_only"
        for i, r in ids.items()
        if decoy[i] and quantiles[float(r["e-value"])] <= 0.01
    )
    output = dict(
        accepted_decoys_by_selection=dict(accepted_decoys),
        scan_selection=counts,
        search_winners=len(ids),
        decoy_winners=sum(decoy.values()),
        accepted_targets=len(rows),
        MYC=myc,
        summary={},
    )
    for key, subset in [
        ("MYC", myc),
        ("other_mass_selected", [r for r in rows if not contains_myc(r) and r["mass_selected"]]),
        ("other_random", [r for r in rows if not contains_myc(r) and r["control"]]),
    ]:
        output["summary"][key] = {
            str(threshold): summary(
                [
                    r
                    for r in subset
                    if threshold == 0
                    or (
                        r["parent_isotope_share"]["10"] is not None
                        and r["parent_isotope_share"]["10"] >= threshold
                    )
                ]
            )
            for threshold in (0, 0.5, 0.75)
        }
    if calibration_rows is not None:
        fraction = int(folder.name.removeprefix("fraction"))
        calibration_rows.extend(dict(row, fraction=fraction) for row in rows)
    return output


def pooled_audit(directories, panel, random_only=False, regions=None):
    winners = []
    for directory in directories:
        ids = read_comet(directory / "selected.txt")
        if random_only:
            with gzip.open(directory / "reporter-scans.jsonl.gz", "rt") as handle:
                random_scans = {r["scan"] for r in map(json.loads, handle) if r["random_control"]}
            ids = {scan: row for scan, row in ids.items() if scan in random_scans}
        winners.extend((row["plain_peptide"], float(row["e-value"]), is_decoy(row)) for row in ids.values())
    qvalues = competition((score, decoy) for _, score, decoy in winners)
    peptide_winners, peptide_q = sequence_competition(winners)
    accepted = []
    calibrations = {}
    for directory in directories:
        part = audit(directory, panel, qvalues, accepted, random_only=random_only)
        calibrations[directory.name] = {
            k: part[k]
            for k in (
                "scan_selection",
                "search_winners",
                "decoy_winners",
                "accepted_targets",
                "accepted_decoys_by_selection",
            )
        }
    for row in accepted:
        score, ambiguous_or_decoy = peptide_winners[row["peptide"].replace("I", "L")]
        row["peptide_q"] = peptide_q[score] if not ambiguous_or_decoy else 1.0
    myc = [row for row in accepted if row["MYC"]]
    loading = control_loading(accepted)
    for row in myc:
        row["control_scaled_egf_pbs"] = {
            time: (
                row["raw_egf_pbs"][time] / loading[time]["median"]
                if loading[time]["median"] and row["raw_egf_pbs"][time] is not None
                else None
            )
            for time in ("1h", "24h")
        }
    loading_omissions = {}
    if len(directories) > 1:
        for n in sorted({r["fraction"] for r in accepted}):
            loading_omissions[str(n)] = control_loading([r for r in accepted if r["fraction"] != n])
    subsets = {
        "MYC": myc,
        "other_mass_selected": [row for row in accepted if row["mass_selected"] and not contains_myc(row)],
        "other_random": [row for row in accepted if row["control"] and not contains_myc(row)],
    }
    if regions:
        for row in myc:
            row["region"] = regions[row["panel_sequence"]]["region"]
        for region in sorted({entry["region"] for entry in regions.values()}):
            subsets[region] = [r for r in myc if r["region"] == region]
        from myc_cleavage_panel import inspect_junction, selected_fragments

        for directory in directories:
            targets = [
                r
                for r in myc
                if r["region"] == "cleavage_spanning"
                and r["fraction"] == int(directory.name.removeprefix("fraction"))
            ]
            if not targets:
                continue
            ids = read_comet(directory / "selected.txt")
            peaks = selected_fragments(directory / "selected.mgf", {r["scan"] for r in targets})
            for row in targets:
                first = regions[row["panel_sequence"]]["first"]
                row["junction_evidence"] = inspect_junction(
                    row["peptide"],
                    first,
                    313,
                    row["charge"],
                    ids[row["scan"]]["modifications"],
                    peaks[row["scan"]],
                )
    summaries = {}
    for key, rows in subsets.items():
        summaries[key] = {}
        for level in ("spectrum", "spectrum_and_peptide"):
            passing = [row for row in rows if level == "spectrum" or row["peptide_q"] <= 0.01]
            summaries[key][level] = {}
            for ppm in (5, 10, 15):
                for cutoff in (0, 0.5, 0.75):
                    selected = [
                        row
                        for row in passing
                        if cutoff == 0 or (row["parent_isotope_share"][str(ppm)] or 0.0) >= cutoff
                    ]
                    summaries[key][level][f"{ppm}ppm_min_share_{cutoff}"] = pooled_summary(selected)
    flank_sensitivity = {}
    for flank in ("0", "0.05", "0.1"):
        flank_sensitivity[flank] = {}
        for cutoff in (0.5, 0.75):
            eligible = [
                r
                for r in myc
                if r["peptide_q"] <= 0.01
                and (r["parent_share_by_extra_window_mz"][flank]["10"] or 0.0) >= cutoff
            ]
            flank_sensitivity[flank][str(cutoff)] = pooled_summary(eligible)
    sensitivity = {}
    for key in ("fraction", "panel_sequence"):
        sensitivity[key] = {}
        for omitted in sorted({row[key] for row in myc}):
            sensitivity[key][str(omitted)] = pooled_summary([row for row in myc if row[key] != omitted])
    return dict(
        flank_sensitivity_spectrum_and_peptide=flank_sensitivity,
        control_protein_loading=loading,
        loading_omit_fraction=loading_omissions,
        fractions=len(directories),
        spectrum_winners=len(winners),
        sequence_winners=len(peptide_winners),
        spectrum_decoy_winners=sum(w[2] for w in winners),
        peptide_decoy_winners=sum(w[1] for w in peptide_winners.values()),
        scans_by_fraction=calibrations,
        MYC=myc,
        summary=summaries,
        leave_one_out=sensitivity,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--pool-fractions", type=int, nargs="+", help="Pool the named fraction directories below folder"
    )
    cli.add_argument("--panel", type=Path, help="Separately registered peptide panel")
    cli.add_argument("--random-only", action="store_true", help="Calibrate only randomly selected spectra")
    args = cli.parse_args()
    panel_path = args.panel or Path(__file__).resolve().parents[1] / "results/myc_mclean_tmt_24h.json"
    prior = json.loads(panel_path.read_bytes())
    panel = {v["sequence"] for v in prior["peptides"]}
    if args.random_only and not args.pool_fractions:
        cli.error("Random-only competition requires the named fraction cohort")
    if args.pool_fractions:
        if len(set(args.pool_fractions)) != len(args.pool_fractions):
            cli.error("Each fraction may enter the cohort once")
        if args.panel:
            regions = {r["sequence"]: r for r in prior["peptides"]}
        else:
            end = "SESGSPSAGGHSKPPHSPLVLK"
            regions = {seq: {"region": "cleavage_ending" if seq == end else "distal"} for seq in panel}
        outcome = pooled_audit(
            [args.folder / f"fraction{n}" for n in sorted(args.pool_fractions)],
            panel,
            random_only=args.random_only,
            regions=regions,
        )
        outcome["calibration_selection"] = (
            "random_only" if args.random_only else "registered_mass_windows_and_random"
        )
    else:
        outcome = audit(args.folder, panel)
    args.output.write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n")
