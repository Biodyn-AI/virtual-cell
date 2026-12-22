"""Reweight prior single-cell pRB fluorescence by DNA groups in later Harvard cultures."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from hms48_source import FIXED, archive_rows, digest, dna_mode
from lineage_clock import load, save
from rb_time_transfer import CHANNELS, HASHES, PALBO, consensus_rounds


def reweighted_median(fluorescence, bands, target_mix):
    values, bands, fractions = np.asarray(fluorescence), np.asarray(bands), np.asarray(target_mix)
    if fractions.shape != (3,) or np.any(fractions < 0) or not np.isclose(fractions.sum(), 1):
        raise ValueError("A DNA mixture needs three nonnegative fractions summing to one")
    counts = np.bincount(bands, minlength=3)
    missing = fractions[counts == 0].sum()
    # Missing recipient mass falls back to the donor marginal distribution.
    per_group = fractions / np.maximum(1, counts)
    weights = per_group[bands] + missing / len(bands)
    order = np.argsort(values, kind="stable")
    order = order[weights[order] > 0]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights, dtype=np.longdouble)
    half = cumulative[-1] / 2
    index = np.searchsorted(cumulative, half - 1e-14)
    value = values[order[index]]
    # Match the ordinary even-sample median when cumulative mass is exactly half.
    if abs(cumulative[index] - half) <= 1e-14 and index + 1 < len(order):
        value = (value + values[order[index + 1]]) / 2
    return float(value), float(missing)


def valid_dna_pairs(arr):
    # Zero fluorescence is an observed signal. DNA grouping requires positive DNA.
    return arr[np.isfinite(arr).all(axis=1) & (arr[:, 0] > 0)]


def cells(raw, hour, channel):
    accession, screen = FIXED[int(hour)]
    if digest(raw / f"LDS-{accession}.tar.gz") != HASHES[int(hour)]:
        raise ValueError("Unexpected source archive")
    wells = defaultdict(list)
    for row in archive_rows(raw, accession, screen):
        wells[row["DrugName"], float(row["Conc"]), row["well"]].append(
            (float(row["IntDAPI"]), float(row[CHANNELS[channel]])))
    arrays = {key: np.asarray(pairs) for key, pairs in wells.items()}
    mode = dna_mode(np.concatenate([a[:, 0] for key, a in arrays.items() if key[0] == "DMSO"]))
    conditions, exclusions = defaultdict(dict), {}
    for (drug, dose, well), arr in arrays.items():
        valid = valid_dna_pairs(arr)
        if not len(valid):
            raise ValueError(f"No valid DNA/protein pairs in {well}")
        if len(arr) != len(valid):
            exclusions[well] = len(arr) - len(valid)
        # Receiving DNA weights include every interpretable DNA value regardless of protein.
        dna = arr[:, 0]
        dna_only = dna[np.isfinite(dna) & (dna > 0)]
        dna_bands = np.digitize(np.log2(dna_only / mode), [.25, .75])
        paired_bands = np.digitize(np.log2(valid[:, 0] / mode), [.25, .75])
        mix = np.bincount(dna_bands, minlength=3) / len(dna_bands)
        conditions[drug, dose][well] = (valid[:, 1], paired_bands, mix)
    return mode, conditions, exclusions


def estimate(donor, recipient):
    """Each source and recipient physical well has equal weight."""
    medians, missing = [], []
    for _, _, proportions in recipient.values():
        for signals, bands, _ in donor.values():
            value, gap = reweighted_median(signals, bands, proportions)
            medians.append(value)
            missing.append(gap)
    return float(np.mean(medians)), max(missing)


def observed(wells):
    return np.mean([np.median(signals) for signals, _, _ in wells.values()])


def phase_mix(raw, prepared):
    rounds = consensus_rounds(prepared)
    donor_mode, donor, donor_exclusions = cells(raw, "24", rounds["24"])
    vehicle_key = ("DMSO", 0.)
    donor_vehicle = donor[vehicle_key]
    reports = {}
    for hour in ("48", "72"):
        mode, target, exclusions = cells(raw, hour, rounds[hour])
        control = target[vehicle_key]
        adjusted_ref, missing_ref = estimate(donor_vehicle, control)
        records = defaultdict(dict)
        for (drug, dose), receiving_wells in target.items():
            if drug == "DMSO":
                continue
            origin = donor[drug, dose]
            adjusted_donor, missing_source = estimate(origin, receiving_wells)
            adjusted_control, missing_control = estimate(control, receiving_wells)
            preds = {"carry_forward": observed(origin) / observed(donor_vehicle),
                     "dna_reweighted_donor": adjusted_donor / adjusted_ref,
                     "receiving_vehicle_dna": adjusted_control / observed(control),
                     "no_change": 1.}
            logs = {m: float(np.log2(fold)) for m, fold in preds.items()}
            logs["phase_blind_equal_average"] = .5 * (logs["carry_forward"] + logs["no_change"])
            logs["equal_log_average"] = .5 * (logs["dna_reweighted_donor"] + logs["receiving_vehicle_dna"])
            truth = float(np.log2(observed(receiving_wells) / observed(control)))
            records[drug][str(dose)] = {"observed": truth, "forecasts": logs,
                                        "max_unsupported_mass": max(missing_ref, missing_source, missing_control),
                                        "dna_frequencies": {w: mix.tolist() for w, (_, _, mix) in receiving_wells.items()}}
        def metrics(rows):
            methods = next(iter(rows.values()))["forecasts"]
            return {m: np.mean([abs(v["forecasts"][m] - v["observed"]) for v in rows.values()]) for m in methods}
        by_drug = {drug: metrics(rows) for drug, rows in records.items()}
        other = [v for drug, v in by_drug.items() if drug != PALBO]
        reports[hour] = {"dna_mode": mode, "excluded_by_well": exclusions, "vehicle_mix": {w: f.tolist() for w, (_, _, f) in control.items()},
                         "records": dict(records), "mae_by_drug": by_drug,
                         "seven_other_drugs": {m: np.mean([v[m] for v in other]) for m in other[0]}}
    return {"donor_vehicle_dna_mode": donor_mode, "donor_excluded_by_well": donor_exclusions,
            "donor_vehicle_mix": {w: f.tolist() for w, (_, _, f) in donor_vehicle.items()},
            "hours": reports}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "prepared", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    report = phase_mix(args.raw, load(args.prepared))
    save(args.output, dict(**report, plates_sha256=digest(args.prepared)))
