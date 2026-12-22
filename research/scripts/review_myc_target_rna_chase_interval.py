"""Sensitivity of MYC target recovery limits to including the early nascent RNA chase."""
import argparse
from math import log2
from pathlib import Path

from fit_human_rna_cohort_decay import STANDARDS, extract, spike_ratio
from review_myc_target_rna_memory import return_hours
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def interval_estimate(counts, samples, minutes):
    """Require agreement of individual replicate rates before using the slowest point estimate."""
    require(len(counts)==len(samples)==4 and minutes>0,"Invalid chase interval")
    if any(n is None or n<10 for n in counts):
        return dict(eligible=False,reason="insufficient counts",longest_minutes=None)
    ratios={s:spike_ratio(counts,samples,s)[1] for s in STANDARDS}
    individual=[v for pair in ratios.values() for v in pair]
    if not all(0<v<1 for v in individual):
        return dict(eligible=False,reason="nondeclining fraction",longest_minutes=None,ratios=ratios)
    half_lives=[-minutes/log2(v) for v in individual]
    spread=max(half_lives)/min(half_lives)
    accepted=spread<=3
    return dict(eligible=accepted,reason="pass" if accepted else "more than threefold dispersion",
                longest_minutes=max(half_lives) if accepted else None,
                rate_spread=spread,all_derived_minutes=half_lives,ratios=ratios)


def endpoint_limits(studies, minutes):
    """Use the same raw and reference-centered receiving cultures as the original calculation."""
    limits={}
    for lab,study in studies.items():
        folds=[study["pooled_EGF_fold"],*study["paired_EGF_folds"]]
        values=[return_hours(f/scale,minutes) for f in folds for scale in (1.,study["reference_RNA_fold"])]
        limits[lab]=max(values) if all(v is not None for v in values) else None
    return limits


def compare(directory):
    original_path=RESULTS/"myc_target_rna_memory.json.gz"
    previous=read_json(original_path)
    names={g["Ensembl"]:(gene,{gene}) for gene,g in previous["genes"].items()}
    first,early=extract(directory,"train",names)
    last,late=extract(directory,"held",names)
    samples=first+last
    require([(s["hour"],s["rep"]) for s in samples]==[(0,1),(0,2),(2,1),(2,2),(6,1),(6,2)],
            "Changed chase sample identities")
    records={}
    for gene,baseline in previous["genes"].items():
        counts=[r["count"] if r else None for r in early[gene]+late[gene]]
        require(counts[2:]==baseline["counts"],"Original target counts changed")
        intervals={}
        for start,end,idx in ((0,2,[0,1,2,3]),(0,6,[0,1,4,5]),(2,6,[2,3,4,5])):
            interval=interval_estimate([counts[i] for i in idx],[samples[i] for i in idx],60*(end-start))
            if start==2:
                require(interval["eligible"]==baseline["chase"]["eligible"],"Original gate cannot be reproduced")
            if interval["eligible"] and "studies" in baseline:
                limits=endpoint_limits(baseline["studies"],interval["longest_minutes"])
                interval["limits_by_lab"]=limits
                interval["both_studies_max_hours"]=max(limits.values()) if None not in limits.values() else None
                if start==2:
                    value=baseline["both_studies_max_return_hours"]
                    computed=interval["both_studies_max_hours"]
                    require((computed is None and value is None) or
                            (computed is not None and value is not None and abs(computed-value)<1e-8),
                            "Could not reproduce 2–6 hour return limit")
            intervals[f"{start}-{end}"]=interval
        records[gene]=dict(counts_in_time_order=counts,intervals=intervals)
    return dict(genes=records,samples=[{k:s[k] for k in ("feature","hour","rep","sha256",*STANDARDS,"spike_ng_each")}
                                        for s in samples],
                registered_baseline_sha256=sha(original_path),script_sha256=sha(Path(__file__)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chase_dir",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    save(args.output,compare(args.chase_dir))
