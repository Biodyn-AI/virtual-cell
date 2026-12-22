"""Apply the EGF-only MYC fragment observer to the shared OSM and EGF+TGFβ assays."""
from math import isfinite, log2
from statistics import median, mean

from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

LIGANDS = {"EGF": "egf", "OSM": "osm", "EGF_TGFB": "egf_tgf"}


def translated_ratios(upper, distal, coefficient):
    require(set(upper)==set(distal) and upper["p1"]==distal["p1"]==1. and
            all(isfinite(x) and x>0 for stocks in (upper,distal) for x in stocks.values()), "Invalid MYC source profiles")
    maximum = min(upper[ch]/distal[ch] for ch in upper)
    feasible = max(0.,coefficient) < maximum and maximum > 0
    folds = {}
    for ch in upper:
        if ch in ("p1","p24"):
            continue
        clock = "p24" if ch.endswith("24") else "p1"
        require(ch.endswith(("1","24")) and upper[clock] - coefficient*distal[clock] > 0, "Invalid source reference")
        folds[ch] = (upper[ch] - coefficient*distal[ch])/(upper[clock] - coefficient*distal[clock])
    return dict(feasible=feasible, max_baseline_intact_fraction=maximum,
                min_fragment_sensitivity=maximum/(maximum-coefficient) if feasible and coefficient>0 else None,
                limiting_channel=min(upper, key=lambda ch:upper[ch]/distal[ch]), folds=folds)


def physical_channels(peptide):
    ratio = peptide["ratios"]
    output = {"p1":1., "p24":ratio["pbs_24over1"]}
    for label, prefix in LIGANDS.items():
        for clock in (1,24):
            value = ratio[f"{prefix}_{clock}h"]
            if value is not None:
                output[label+str(clock)] = value * output["p"+str(clock)]
        if label+"24" in output and label+"1" in output:
            require(abs(output[label+"24"]/output[label+"1"]/ratio[prefix+"_24over1"]-1) < 1e-9,
                    "Inconsistent ligand channels")
    return output


def pool(profiles):
    return {ch: 2**median(log2(p[ch]) for p in profiles if ch in p)
            for ch in sorted(set().union(*(p.keys() for p in profiles)))}


def evaluate():
    paths = {k: RESULTS/v for k,v in {
        "calibration":"myc_two_clock_fragment_observer.json.gz","regions":"myc_measured_proteoform_regions.json.gz",
        "observations":"myc_cross_study_platforms.json"}.items()}
    digests={k:sha(p) for k,p in paths.items()}
    require(digests["calibration"]=="f6a1800898cfaccea42b98e5c084d3043f01d9a0dd864941538010477b613f39"
            and digests["regions"]=="1196b4d3ab8c0dc6502be1ff69bb9d4b0cca9ddc2a78d903273a9076bbf19250"
            and digests["observations"]=="18d6141f3dba3bcccdac4095fa6269cdbc479b452fb3842b36b2ff4c73ccf9fb",
            "Changed donor or receiving measurements")
    fit, sources, other = (read_json(paths[k]) for k in ("calibration","regions","observations"))
    upper = physical_channels(sources["peptides"]["SESGSPSAGGHSKPPHSPLVLK"])
    regions = {}
    coverage = {}
    for site in sources["conditions"]["egf_24h"]["distal_regions"]["regions"]:
        left, right = site["start"], site["end_exclusive"]
        members = [physical_channels(p) for p in sources["peptides"].values() if
                   left<=p["isoforms"]["2"]["start_1based"]<=p["isoforms"]["2"]["end_inclusive"]<right]
        require(members, "Empty distal region")
        name = f"{left}-{right-1}"
        regions[name] = pool(members)
        require(set(regions[name]) == set(upper), "A whole distal region is missing for a condition")
        coverage[name] = {ch:sum(ch in member for member in members) for ch in upper}
    measured = {k+str(t): other["MYC_arms"][k]["RPPA"][f"{k}_over_PBS_{t}h"] for k in LIGANDS for t in (1,24)}
    held = [k+str(t) for k in ("OSM","EGF_TGFB") for t in (1,24)]
    profiles = {}
    for omitted in [None,*regions]:
        name = "four_regions" if omitted is None else "omit_"+omitted
        intact = pool([r for k,r in regions.items() if k!=omitted])
        trained = fit["profiles"][name]["comparisons"]["arm_medians"]
        transferred = translated_ratios(upper, intact, trained["k"])
        require(abs(transferred["folds"]["EGF24"]-trained["replayed_late"]) < 1e-9, "Failed original calibration replay")
        observed = {}
        for target in held:
            base = "p24" if target.endswith("24") else "p1"
            observed[target] = dict(antibody=measured[target], upstream=upper[target]/upper[base],
                                    distal=intact[target]/intact[base], translated=transferred["folds"][target])
        errors = {}
        for method in ("constant","upstream","distal","translated"):
            folds = [(1. if method=="constant" else row[method], row["antibody"]) for row in observed.values()]
            errors[method]=mean(abs(log2(a/b)) for a,b in folds) if all(a>0 for a,b in folds) else None
        profiles[name] = dict(observer=transferred, original_k=trained["k"], held_measurements=observed,
                              four_held_clock_MAE=errors)
    return dict(profiles=profiles, sequences_per_region_channel=coverage, sources=digests, plan_sha256=sha(ROOT/"docs/MYC_FRAGMENT_CROSS_LIGAND_PLAN.md"))


if __name__=="__main__":
    save(RESULTS/"myc_fragment_held_ligands.json.gz", evaluate())
