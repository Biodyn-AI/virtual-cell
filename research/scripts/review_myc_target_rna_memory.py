"""Bound the duration of unregulated RNA recovery after an earlier repressive input."""
import argparse
from math import isfinite, log, log1p, log2, sqrt
from pathlib import Path

from fit_human_rna_cohort_decay import STANDARDS, extract, spike_ratio
from review_myc_perturbation_footprint import contrast, read_receivers
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def return_hours(fold, half_minutes):
    require(isfinite(fold) and isfinite(half_minutes) and min(fold, half_minutes)>0, "Invalid fold or half-life")
    if fold >= 1:
        return None
    # The slowest possible recovery starts with no mature RNA molecules.
    return -half_minutes*log1p(-fold)/(60*log(2))


def chase_half(counts, samples):
    if any(c is None or c < 10 for c in counts):
        return dict(eligible=False, reason="Insufficient chase counts or missing identity")
    ratios = {s:spike_ratio(counts,samples,s) for s in STANDARDS}
    fractions = [r for _,pair in ratios.values() for r in pair]
    if not all(0 < r < 1 for r in fractions):
        return dict(eligible=False, reason="At least one nondeclining replicate or standard", ratios=ratios)
    rates = [-log(r)/240 for r in fractions]
    if max(rates)>3*min(rates):
        return dict(eligible=False,reason="More than threefold spread in measured decay rates", ratios=ratios)
    typical = sqrt(ratios[STANDARDS[0]][0]*ratios[STANDARDS[1]][0])
    return dict(eligible=True,ratios=ratios,longest_minutes=log(2)/min(rates),
                pooled_minutes=-240/log2(typical))


def run(chase_dir, gross_dir, mclean_dir):
    prior_path = RESULTS/"myc_paired_rna_protein_scale.json.gz"
    panel_path = RESULTS/"myc_consensus_targets.json.gz"
    earlier = read_json(prior_path)
    panel = read_json(panel_path)["panels"]["50"]["EGF_panel"]["down"]
    require(len(set(panel))==len(panel)==34, "Changed repressed target panel")
    frame, symbols, blocks, source_hashes = read_receivers(gross_dir,mclean_dir,earlier)
    names = {ens:(symbols[ens],{symbols[ens]}) for ens in panel}
    require(len({g for g,_ in names.values()})==len(panel), "Ambiguous target gene symbols")
    first, train = extract(chase_dir,"train",names)
    second, held = extract(chase_dir,"held",names)
    samples = first[2:]+second
    require([(v["hour"],v["rep"]) for v in samples]==[(2,1),(2,2),(6,1),(6,2)], "Wrong chase endpoints")
    pooled = {lab:contrast(frame,pairs) for lab,pairs in blocks.items()}
    records = {}
    for ens in panel:
        gene=symbols[ens]
        rows=train[gene][2:]+held[gene]
        require(len({r["bases"] for r in rows if r})<=1, "Chase feature length changes")
        counts = [r["count"] if r else None for r in rows]
        fitted = chase_half(counts,samples)
        record = dict(Ensembl=ens,counts=counts,chase=fitted)
        records[gene]=record
        if not fitted["eligible"]:
            continue
        by_lab = {}
        for lab,pairs in blocks.items():
            factors = earlier["full_native_reference"]["MYC"][lab]["RNA_reference_fold"]
            values = [float(2**pooled[lab][ens])]+[float(frame.at[ens,t]/frame.at[ens,c]) for c,t in pairs]
            duration = [return_hours(r/scale,fitted["longest_minutes"]) for r in values for scale in (1.,factors)]
            by_lab[lab] = dict(pooled_EGF_fold=values[0],paired_EGF_folds=values[1:],
                                reference_RNA_fold=factors,pooled_half_life_bound_hours=return_hours(values[0],fitted["pooled_minutes"]),
                                max_return_hours=max(duration) if all(v is not None for v in duration) else None)
        limits = [r["max_return_hours"] for r in by_lab.values()]
        record.update(studies=by_lab,both_studies_max_return_hours=max(limits) if all(x is not None for x in limits) else None)
    thresholds = {h:sorted(g for g,r in records.items() if r.get("both_studies_max_return_hours") is not None
                           and r["both_studies_max_return_hours"]<h) for h in (2,4,8)}
    source_hashes.update({r["feature"]+".tsv":r["sha256"] for r in first+second})
    return dict(genes=records, thresholds_hours=thresholds, source_sha256=source_hashes,
                panel_sha256=sha(panel_path), assay_sha256=sha(prior_path),
                protocol_sha256=sha(RESULTS.parent/"docs/MYC_TARGET_RNA_MEMORY_PLAN.md"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chase_dir",type=Path)
    parser.add_argument("gross_dir",type=Path)
    parser.add_argument("mclean_dir",type=Path)
    args=parser.parse_args()
    save(RESULTS/"myc_target_rna_memory.json.gz",run(args.chase_dir,args.gross_dir,args.mclean_dir))
