"""Can a single antibody sensitivity explain all six MYC measurements across ligands?"""
import argparse
from itertools import product
from math import inf, isfinite
from pathlib import Path

from audit_myc_assay_contexts import gross_rppa, paired_log2
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def coefficient_interval(rows, ceiling, slack=0.):
    """Intersect fold envelopes for (U - k I) / (U0 - k I0), with k < ceiling."""
    low, high = -inf, ceiling
    for upper, distal, base_upper, base_distal, lower_fold, upper_fold in rows:
        require(0 < lower_fold <= upper_fold and min(upper, distal, base_upper, base_distal) > 0,
                "Expected positive abundances and ordered antibody bounds")
        lower_fold /= 2**slack
        upper_fold *= 2**slack
        # The physical ceiling keeps the control denominator positive. Each fold
        # bound therefore becomes a linear inequality of the form slope*k >= offset.
        for slope, offset in ((lower_fold*base_distal-distal, lower_fold*base_upper-upper),
                              (distal-upper_fold*base_distal, upper-upper_fold*base_upper)):
            if slope > 0:
                low = max(low, offset/slope)
            elif slope < 0:
                high = min(high, offset/slope)
            elif offset > 0:
                return None
    if low >= ceiling or high < low - 1e-12:
        return None
    return (low if isfinite(low) else None, max(low, high))


def minimum_slack(rows, ceiling):
    """Smallest symmetric log2 relaxation allowing all of the specified intervals."""
    if coefficient_interval(rows, ceiling) is not None:
        return 0.
    low, high = 0., 1.
    while coefficient_interval(rows, ceiling, high) is None:
        high *= 2.
    for _ in range(48):
        middle = (low + high)/2
        if coefficient_interval(rows, ceiling, middle) is None:
            low = middle
        else:
            high = middle
    return high


def physical_collections(folder, composition, expected_hashes):
    for name in ("gross_7.xlsx", "gross_25.xlsx"):
        require(sha(folder/name) == expected_hashes[name], "Unexpected original Gross workbook")
    _, matrix, annotations = gross_rppa(folder)
    observed = {}
    for clock in (1, 24):
        arms = {}
        for ligand in ("PBS", "EGF", "OSM", "TGFB"):
            members = composition[ligand]["specimen_ids_by_hour_and_replicate"][str(clock)]
            require(set(members) == set("ABC"), "Incomplete Gross biological collections")
            signals = {}
            for rep, specimen in members.items():
                meta = annotations.loc[specimen]
                require(meta["replicate"] == rep and meta["experimentalTimePoint"] == clock and
                        meta["ligand"] == ligand and meta["secondLigand"] == ("EGF" if ligand == "TGFB" else "none")
                        and meta["studySite"] == "OHSU" and meta["collection"] == "C1" and meta["RPPA_QCpass"],
                        "Unexpected physical assay")
                signals[rep] = float(matrix.at["c-Myc", specimen])
            arms[ligand] = signals
        for ligand in ("EGF", "OSM", "TGFB"):
            name = ("EGF_TGFB" if ligand == "TGFB" else ligand) + str(clock)
            paired = paired_log2(arms[ligand], arms["PBS"])
            unpaired = [2**(a-b) for a, b in product(arms[ligand].values(), arms["PBS"].values())]
            observed[name] = dict(paired=paired["paired_fold"], arm_medians=paired["fold_from_arm_medians"],
                                  paired_range=[min(paired["paired_fold"].values()), max(paired["paired_fold"].values())],
                                  unpaired_range=[min(unpaired), max(unpaired)])
    return observed


def assess(folder):
    sources = [RESULTS/name for name in ("myc_assay_contexts.json", "gross_rppa_treatment_composition.json",
                "myc_two_clock_fragment_observer.json.gz", "myc_fragment_held_ligands.json.gz")]
    context, specimens, early_late, transfer = map(read_json, sources)
    observed = physical_collections(folder, specimens["conditions"], context["sha256"])
    profiles = {}
    for name, evidence in transfer["profiles"].items():
        upper, distal = early_late["upper"], early_late["profiles"][name]["distal"]
        rows = {}
        for label, collections in observed.items():
            clock = "24" if label.endswith("24") else "1"
            base = "p" + clock
            if label in ("EGF1", "EGF24"):
                u, d = upper["e"+clock], distal["e"+clock]
                antibody = early_late["gross_observations"]["arm_medians"][clock]
            else:
                held = evidence["held_measurements"][label]
                u, d = held["upstream"]*upper[base], held["distal"]*distal[base]
                antibody = held["antibody"]
            require(abs(antibody/collections["arm_medians"]-1) < 1e-8, "Gross arm medians failed replay")
            rows[label] = (u, d, upper[base], distal[base])
        ceiling = min(v/w for u, d, b, f in rows.values() for v,w in ((u,d),(b,f)))
        require(abs(ceiling-evidence["observer"]["max_baseline_intact_fraction"]) < 1e-10,
                "Different physical admissibility limit")
        groups = {key: [key] for key in rows}
        groups.update(all_six=list(rows), late_only=[k for k in rows if k.endswith("24")],
                      egf_and_combined_late=["EGF24","EGF_TGFB24"])
        comparisons = {}
        for group, keys in groups.items():
            comparisons[group] = {}
            for method in ("paired_range", "unpaired_range"):
                selected = [(*rows[key], *observed[key][method]) for key in keys]
                comparisons[group][method] = dict(interval=coefficient_interval(selected, ceiling),
                                                   required_extra_log2=minimum_slack(selected, ceiling))
        profiles[name] = dict(physical_upper_limit=ceiling, comparisons=comparisons)
    return dict(observed=observed, profiles=profiles, source_hashes={p.name:sha(p) for p in sources},
                workbook_hashes={name:context["sha256"][name] for name in ("gross_7.xlsx","gross_25.xlsx")},
                reviewer_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_folder", type=Path)
    args = parser.parse_args()
    save(RESULTS/"myc_fragment_collection_feasibility.json.gz", assess(args.source_folder))
