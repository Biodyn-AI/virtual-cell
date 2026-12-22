"""Estimate effective 2→6 h exonic cohort loss in growing MCF10A and build its bounded RNA model."""
import argparse
from hashlib import sha256
from math import isclose, isfinite, log, sqrt
from pathlib import Path

from fit_human_rna_cohort_decay import HALVES, STANDARDS, extract, identities, spike_ratio
from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha

PLAN = ROOT/"docs/HUMAN_MATURE_RNA_CHASE_PROTOCOL.md"
FIT = RESULTS/"human_mature_rna_chase_fit.json.gz"
PARENT_SHA = "84f4dbff7108e536a7533016a9db8369a673fc3b218a394f72f9fb915a1ed216"


def estimate(counts,samples,native_half_min):
    require([(s["hour"],s["rep"]) for s in samples] == [(2,1),(2,2),(6,1),(6,2)], "Wrong mature chase clocks or replicate identities")
    require(isfinite(native_half_min) and native_half_min>0, "Invalid native RNA half-life")
    row = dict(eligible=False, native_half_min=native_half_min, shrunk_multiplier=1.,full_multiplier=1.)
    if len(counts)!=4 or any(c is None or not isfinite(c) or c<10 for c in counts):
        return dict(**row,reason="missing identity or fewer than ten reads")
    ratios = {s:spike_ratio(counts,samples,s) for s in STANDARDS}
    fraction = sqrt(ratios[STANDARDS[0]][0]*ratios[STANDARDS[1]][0])
    rates = {s:[-log(f)/240 for f in pair[1]] for s,pair in ratios.items()}
    individual = [v for values in rates.values() for v in values]
    row.update(observed_fraction=fraction, spike_fractions=ratios,replicate_rates_per_min=rates,
               empirical_half_min=-240*log(2)/log(fraction) if 0<fraction<1 else None)
    if min(individual)<=0:
        row["reason"]="nondeclining replicate or spike"
    elif max(individual)>3*min(individual):
        row["reason"]="rates span more than threefold"
    else:
        require(0<fraction<1, "Declining paired signals gave a nondeclining pooled fraction")
        raw = native_half_min/row["empirical_half_min"]
        row.update(eligible=True, raw_multiplier=raw,full_multiplier=min(4.,max(.25,raw)),
                   shrunk_multiplier=min(4.,max(.25,sqrt(raw))))
    return row


def fit(folder):
    from fit_erk_rna_response import background
    from vhcell.flat_rna_promoters import constitutive_rates
    from vhcell.rna_kinetics_profiles import apply_turnover
    from vhcell.rna_regulation_profiles import build_research_profile

    names,targets,hard=identities()
    names={stable:record for stable,record in names.items() if record[0] in targets}
    early,first=extract(folder,"train",names)
    late,last=extract(folder,"held",names)
    samples=early[2:]+late
    native=read_json(HALVES)["half_life_minutes"]
    mixed,_=build_research_profile(background(),"mixed-cycle",RESULTS)
    rates=constitutive_rates(mixed,list(targets)+["CDH1"])
    parent,_=build_research_profile(background(),"flat90-pol2",RESULTS)
    require(sha256(parent.encode()).hexdigest()==PARENT_SHA, "Wrong polymerase-informed parent")
    genes={}
    for gene in sorted(targets):
        rows=first[gene][2:]+last[gene]
        require(len({r["bases"] for r in rows if r})<=1, "Mature sense-exon span changed for "+gene)
        require(isclose(log(2)/(60*rates[gene][2]),native[gene],rel_tol=1e-10), "Native lifetime drift: "+gene)
        record=estimate([r["count"] if r else None for r in rows],samples,native[gene])
        genes[gene]=dict(source_rows=rows,**record)
    models={}
    for strength in ("shrunk","full"):
        factors={g:r[strength+"_multiplier"] for g,r in genes.items() if r["eligible"]}
        model=apply_turnover(parent,rates,factors)
        models[strength]=dict(multipliers=factors,sbml_sha256=sha256(model.encode()).hexdigest())
    return dict(interval_min=240, genes=genes,models=models, parent_sha256=PARENT_SHA, samples=samples,
                persistent=hard, plan_sha256=sha(PLAN), native_rate_sha256=sha(HALVES),runner_sha256=sha(Path(__file__)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args=cli.parse_args()
    report=fit(args.folder)
    save(FIT,report)
    print("Edited",len(report["models"]["shrunk"]["multipliers"]),report["models"]["shrunk"],"fit",sha(FIT),flush=True)
