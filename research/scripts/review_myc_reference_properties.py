"""Test whether matched rapidly replaced or nuclear proteins share the late MYC shift."""
import argparse
import csv
import io
from math import exp2, isfinite, log2
from pathlib import Path
from statistics import geometric_mean, median
from zipfile import ZipFile

from scipy.stats import spearmanr

from review_osm_protein_renewal import PULSE, PULSE_SHA, donor_times
from score_flat90_transfer import RESULTS, read_json, require, save, sha


HPA_SHA = "a9466882bd3328416bcde77c32a6bcb2a17d70183af90e98d032f6f5f781d504"
NUCLEAR = {"Nucleoplasm", "Nuclear bodies", "Nuclear speckles", "Nucleoli",
           "Nucleoli fibrillar center", "Nucleoli rim", "Nuclear membrane"}


def location_class(row, allow_approved=False):
    """Keep mixed or incompletely validated main locations outside either group."""
    main = set(filter(None, row["Main location"].split(";")))
    fields = ("Enhanced", "Supported", "Approved") if allow_approved else ("Enhanced", "Supported")
    supported = {site for field in fields for site in row[field].split(";") if site}
    if main and main <= supported:
        if main <= NUCLEAR:
            return "nuclear"
        if main == {"Cytosol"}:
            return "cytosol"
    return None


def half_life(record, accession, relaxed=False):
    if not record or record["accession"] != accession:
        return None
    fits = [fit["half"] for fit in record["fits"].values()
            if fit["usable"] and (relaxed or fit["R2"] >= 0.80)]
    if len(fits) == 2 or (relaxed and fits):
        return geometric_mean(fits)
    return None


def extreme_quarters(halves):
    ordered = sorted(halves.values())
    size = len(ordered) // 4
    if not size:
        return [], []
    return (sorted(g for g,h in halves.items() if h <= ordered[size-1]),
            sorted(g for g,h in halves.items() if h >= ordered[-size]))


def summarize(genes, folds, target):
    genes = sorted(genes)
    require("MYC" not in genes and len(set(genes)) == len(genes), "Invalid control group")
    logs = [log2(folds[g]) for g in genes]
    require(all(map(isfinite, logs)) and isfinite(log2(target)), "Invalid paired assay fold")
    middle = median(logs) if logs else None
    omissions = [median(logs[:i]+logs[i+1:]) for i in range(len(logs))] if len(logs)>1 else []
    return dict(genes=genes, count=len(genes), median_fold=exp2(middle) if logs else None,
                MYC_remaining_fold=target/exp2(middle) if logs else None,
                omission_median_fold_range=[exp2(min(omissions)), exp2(max(omissions))] if omissions else None,
                robust_half_gap=min([middle, *omissions]) >= log2(target)/2 if omissions else None)


def run(pulse_dir, atlas):
    scale_path = RESULTS / "myc_paired_rna_protein_scale.json.gz"
    mapping_path = RESULTS / "myc_cross_study_platforms.json"
    scale = read_json(scale_path)
    accession = read_json(mapping_path)["shared_antibodies"]
    refs = sorted(scale["panels"]["primary"])
    folds = scale["reference_gene_centered_D"]
    require(set(refs) == set(folds) and len(refs) == 108 and "MYC" not in refs, "Changed reference panel")
    target = scale["results"]["primary"]["MYC"]["centered_D"]
    require(target > 1 and sha(atlas) == HPA_SHA, "Changed late-MYC contrast or location source")
    ids = {}
    for gene in refs:
        entry = scale["enrollment"][gene]
        require(len(entry["gross_ids"]) == 1 and entry["gross_ids"] == entry["mclean_ids"], "Ambiguous mapping")
        ids[gene] = entry["gross_ids"][0]
    require(len(set(ids.values())) == len(refs), "Duplicate Ensembl mapping")
    with ZipFile(atlas) as archive:
        with archive.open("subcellular_location.tsv") as raw:
            observations = {}
            for row in csv.DictReader(io.TextIOWrapper(raw), delimiter="\t"):
                if row["Gene"] in ids.values():
                    require(row["Gene"] not in observations, "Repeated atlas identity")
                    observations[row["Gene"]] = row

    times = donor_times(pulse_dir, refs)
    profiles = {}
    for relaxed in (False, True):
        halves = {}
        locations = {}
        for gene in refs:
            value = half_life(times.get(gene), accession[gene]["accession"], relaxed=relaxed)
            if value is not None:
                halves[gene] = value
            entry = observations.get(ids[gene])
            if entry:
                locations[gene] = location_class(entry, allow_approved=relaxed)
        fast, slow = extreme_quarters(halves)
        nuclear = sorted(g for g,v in locations.items() if v == "nuclear")
        cytosol = sorted(g for g,v in locations.items() if v == "cytosol")
        groups = dict(fast=fast, slow=slow, nuclear=nuclear, cytosol=cytosol,
                      fast_nuclear=sorted(set(fast) & set(nuclear)))
        summaries = {key:summarize(genes,folds,target) for key,genes in groups.items()}
        comparisons = {}
        for first, second in (("fast","slow"),("nuclear","cytosol")):
            numerator, denominator = (summaries[k]["median_fold"] for k in (first,second))
            comparisons[f"{first}_over_{second}"] = numerator/denominator if numerator and denominator else None
        corr = None
        if len(set(halves.values())) > 1 and len({folds[g] for g in halves}) > 1:
            corr = float(spearmanr(list(halves.values()), [log2(folds[g]) for g in halves]).statistic)
        profiles["relaxed" if relaxed else "primary"] = dict(
            half_life_hours=halves, location=locations, groups=summaries, class_comparison=comparisons,
            half_life_spearman_rho=corr)
    return dict(MYC_centered_fold_ratio=target, reference_fold_ratio=folds, profiles=profiles,
                source_sha256={scale_path.name:sha(scale_path), mapping_path.name:sha(mapping_path),
                               PULSE:PULSE_SHA, atlas.name:HPA_SHA},
                protocol_sha256=sha(RESULTS.parent/"docs/MYC_REFERENCE_TURNOVER_LOCATION_PLAN.md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pulse_directory", type=Path)
    parser.add_argument("atlas_zip", type=Path)
    args = parser.parse_args()
    save(RESULTS/"myc_reference_properties.json.gz", run(args.pulse_directory, args.atlas_zip))
