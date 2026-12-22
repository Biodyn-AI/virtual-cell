"""Replay the frozen mature-chase profile and polymerase parent at each study's preparation and clock."""
import argparse
from collections import defaultdict
from hashlib import sha256
from math import isfinite, log2
from statistics import mean

from fit_human_mature_rna_chase import FIT, PARENT_SHA
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_gupta_rna_stock import SCORE, evaluate, guide_contrasts
from zeisel_precursor import MISSES

ARMS={"parent":"flat90-pol2","candidate":"flat90-mature-chase","unshrunk":"unshrunk sensitivity"}
TRANSFER=RESULTS/"human_mature_rna_transfer_review.json.gz"


def cohorts():
    from forecast_flat_rna_promoters import PROTOCOLS
    studies={}
    for series in ("GSE69822","GSE53405","GSE6784","GSE14987","GSE33538","GSE24391"):
        protocol_study=series in ("GSE14987","GSE33538")
        suffix="_protocol_score" if protocol_study else "_score"
        path=RESULTS/("flat90_"+series.lower()+suffix+".json.gz")
        source=read_json(path)
        minutes=source["minutes"]
        if protocol_study:
            hours,ng=source["central_preparation"]
            dose,paired=.156*ng,source["reference"]=="matched_pbs"
            genes=source["central"]["summaries"]["resolved"]["genes"]
            curves=source["observed_log2"]
        else:
            hours,dose,clock,paired=PROTOCOLS[series]
            require(clock==minutes,"RNA clock changed: "+series)
            summary=source["summaries"].get("resolved",source["summaries"])
            genes=summary["complete_curve"]["genes"]
            curves={g:r["observed_log2"] for g,r in source["genes"].items()}
        studies[series]=dict(minutes=minutes,hours=hours,dose=dose,paired=paired,
                             observed={g:curves[g] for g in genes},source_sha256=sha(path))
    primary=read_json(SCORE)
    studies["E-MTAB-9881"]=dict(minutes=[0,30,90,180],hours=48,dose=3.12,paired=False,
        observed={g:r["observed"]["guide_balanced"] for g,r in primary["genes"].items() if r["eligible"]},
        source_sha256=sha(SCORE))
    targets=set(read_json(FIT)["genes"])
    for series,row in studies.items():
        require(set(row["observed"])<=targets,"Unexpected observed gene: "+series)
        require(all(len(v)==len(row["minutes"]) and v[0]==0 and all(isfinite(x) for x in v)
                    for v in row["observed"].values()),"Incomplete primary observation: "+series)
    return studies


def subset_curves(curves,shared_minutes,study_minutes):
    indices=[shared_minutes.index(t) for t in study_minutes]
    return {g:[v[i] for i in indices] for g,v in curves.items()}


def expected_digest(arm,fit):
    if arm=="parent":
        return PARENT_SHA
    return fit["models"]["full" if arm=="unshrunk" else "shrunk"]["sbml_sha256"]


def build_arm(arm,fit):
    from fit_erk_rna_response import background
    from vhcell.rna_regulation_profiles import build_research_profile
    basal=background()
    if arm=="unshrunk":
        from vhcell.flat_rna_promoters import constitutive_rates
        from vhcell.rna_kinetics_profiles import apply_turnover
        mixed,_=build_research_profile(basal,"mixed-cycle",RESULTS)
        parent,_=build_research_profile(basal,ARMS["parent"],RESULTS)
        factors=fit["models"]["full"]["multipliers"]
        native=constitutive_rates(mixed,[*fit["genes"],"CDH1"])
        model=apply_turnover(parent,native,factors)
    else:
        model,_=build_research_profile(basal,ARMS[arm],RESULTS)
    require(sha256(model.encode()).hexdigest()==expected_digest(arm,fit),"RNA model identity changed")
    return model


def predictions(arm,studies):
    from fit_erk_rna_response import forecast
    from score_pol2_rna_transfer import paired_forecast
    fit=read_json(FIT)
    genes=sorted(fit["genes"])
    profile=ARMS[arm]
    model=build_arm(arm,fit)
    expected=expected_digest(arm,fit)
    groups=defaultdict(list)
    for series,row in studies.items():
        groups[(row["hours"],row["dose"],row["paired"])].append(series)
    forecasts={}
    for (hours,dose,paired),members in groups.items():
        # Shared preparation, bolus and reference allow one solve at the union of requested clocks.
        minutes=sorted({t for name in members for t in studies[name]["minutes"]})
        label="+".join(members)
        run=forecast(model,genes,label,protocol=(hours,dose,minutes),paired=paired)
        curves=paired_forecast(run,label,hours,dose,minutes,paired)
        for name in members:
            forecasts[name]=dict(log2=subset_curves(curves,minutes,studies[name]["minutes"]),
                shared_minutes=minutes,precision=run["all_state_precision"])
        print(profile,members,"complete",flush=True)
    if arm=="parent":
        original=read_json(RESULTS/"pol2_transient_carrera.json.gz")
        difference=max(abs(a-log2(b)) for g in genes for a,b in
            zip(forecasts["E-MTAB-9881"]["log2"][g],original["genes"][g]["mature_fold"]))
        require(original["sbml_sha256"]==expected and difference<1e-7,"Frozen Carrera parent failed replay")
    return dict(profile=profile,sbml_sha256=expected,fit_sha256=sha(FIT),studies=forecasts)


def summarize(observed,parent,candidate,edited):
    indices=list(range(1,len(next(iter(observed.values())))))
    panels=dict(all=sorted(observed),edited=sorted(edited),persistent_misses=MISSES)
    arms=dict(parent=parent,candidate=candidate,constant={g:[0.]*(len(indices)+1) for g in observed})
    metrics={p:evaluate(arms,observed,genes,indices) for p,genes in panels.items()}
    times={p:[evaluate(arms,observed,genes,[i]) for i in indices] for p,genes in panels.items()}
    rows={}
    for gene,curve in observed.items():
        losses={a:mean(abs(pred[gene][i]-curve[i]) for i in indices) for a,pred in arms.items()}
        rows[gene]=dict(observed=curve,mae=losses,gain_vs_parent=losses["parent"]-losses["candidate"])
    return dict(panels=metrics,per_minute=times,genes=rows)


def replay_path(arm):
    return RESULTS/("human_mature_rna_"+arm+"_replay.json.gz")


def review(studies):
    fit=read_json(FIT)
    edited=sorted(fit["models"]["shrunk"]["multipliers"])
    runs={a:read_json(replay_path(a)) for a in ARMS}
    for a,r in runs.items():
        require(r["sbml_sha256"]==expected_digest(a,fit) and r["fit_sha256"]==sha(FIT),"Mismatched simulated RNA profile")
    scores={}
    for series,row in studies.items():
        pred={a:r["studies"][series]["log2"] for a,r in runs.items()}
        scores[series]={k:v for k,v in row.items() if k!="observed"}
        scores[series].update(summarize(row["observed"],pred["parent"],pred["candidate"],edited))
        indices=list(range(1,len(row["minutes"])))
        scores[series]["unshrunk_sensitivity"]={p:evaluate({"unshrunk":pred["unshrunk"]},row["observed"],genes,indices)["unshrunk"]
            for p,genes in (("all",sorted(row["observed"])),("edited",edited),("persistent_misses",MISSES))}
    carrera=read_json(SCORE)
    sensitive={}
    projections=[runs[a]["studies"]["E-MTAB-9881"]["log2"] for a in ("parent","candidate")]
    for method,field in (("primary","tpm"),("estimated_counts","estimated_counts"),("unscaled_TPM","tpm")):
        factors=carrera["summary"][method]["size_factors"]
        curves={g:guide_contrasts(r[field],factors) for g,r in carrera["genes"].items() if r["eligible"]}
        sensitive[method]={label:summarize({g:v[label] for g,v in curves.items()},*projections,edited)["panels"]
                           for label in ("guide_balanced","NT1","NT2","NT1_rep1","NT1_rep2")}
    require(sensitive["primary"]["guide_balanced"]==scores["E-MTAB-9881"]["panels"],"Primary guide replay changed")
    return dict(fit_sha256=sha(FIT),replay_sha256={a:sha(replay_path(a)) for a in ARMS},
                edited=edited,studies=scores,carrera_sensitivity=sensitive)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=[*ARMS,"review"])
    action=cli.parse_args().action
    studies=cohorts()
    if action=="review":
        save(TRANSFER,review(studies))
    else:
        save(replay_path(action),predictions(action,studies))
