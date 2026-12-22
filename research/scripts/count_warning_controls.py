"""Compare onset warnings with cross-screen peers and completed positive-dose references."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from count_warning import (FILES, budget_metrics, completed_reference, fit, future_loss,
                           other_screens, prefix, read_assay, report, replica_growth, screen_rows)
from count_warning_confirm import LANDMARKS
from count_live_transfer_challenge import apply_logit
from count_warning_triage import priorities
from death_benchmark_counts import HARVARD
from decline_balance_source import read_march
from lineage_clock import load, save


def harvard_curves(raw):
    curves = {}
    for accession in (1408,1409,1410):
        for (drug,dose),plates in read_march(raw,accession).items():
            for plate,t,values in plates:
                group = f"{accession}/{plate}"
                curves[group,"MCF10A",drug,dose,f"{drug}/{dose}"] = (t,values[:,0])
                curves.setdefault((group,"MCF10A","control",0.,"control"),(t,values[:,1]))
    return curves


def coverage(curves, clock):
    census=Counter()
    for (_,_,_,dose,_),(t,y) in curves.items():
        if dose <= 0:
            continue
        census["treated"] += 1
        p=prefix(t,y,clock)
        if p:
            census["clock_and_history"] += 1
            if p["eligible"]:
                census["eligible_prefix"] += 1
                if future_loss(t,y,p["origin"],p["start"]) is not None:
                    census["endpoint_evaluable"] += 1
    return dict(census)


def compare(rows):
    for r in rows:
        r["references"]={}
    completed_reference(rows)
    scores = report(rows)
    if rows[0]["screen"] == "Harvard":
        grouped = defaultdict(list)
        for r in rows:
            grouped[r["drug"],r["dose"]].append(r)
        matched=[]
        for r in rows:
            others=[s["event"] for s in grouped[r["drug"],r["dose"]]
                    if s["plate"].split("/")[0] != r["plate"].split("/")[0]]
            if others:
                matched.append(dict(r,prob=dict(r["prob"],historical_recording=sum(others)/len(others))))
        if matched:
            y=[r["event"] for r in matched]
            scores["historical_recording"]=dict(n=len(y),events=sum(y),metrics={
                k:budget_metrics([r["prob"][k] for r in matched],y) for k in sorted(matched[0]["prob"])})
    return scores


def audit(raw, development, confirmation, frozen, output):
    training = load(development)["predictions"]
    held = load(confirmation)
    frozen = load(frozen)
    output_by_screen={}
    for screen,old in held.items():
        curves=harvard_curves(raw) if screen=="Harvard" else read_assay(raw,screen)
        peers=defaultdict(list)
        for (plate,line,drug,dose,well),(t,y) in curves.items():
            peers[plate,line,drug,dose].append((well,t,y))
        names=HARVARD if screen=="Harvard" else {d for _,_,d,dose,_ in curves if dose>0}
        bank=other_screens(training,screen,names)
        current=[r for r in screen_rows(curves,screen,LANDMARKS) if r["eligible"] and r["adjacent"] is not None
                 and r["vehicle"] is not None]
        old_rows={(r["plate"],r["well"],r["clock"]):r for r in old["rows"]}
        by={}
        for clock,previous in LANDMARKS.items():
            rows=[r for r in current if r["clock"]==clock]
            record=dict(coverage=coverage(curves,clock))
            by[str(clock)]=record
            if not rows:
                continue
            predictions=[]
            for r in rows:
                source=old_rows[r["plate"],r["well"],clock]
                if r["event"]!=source["event"] or r["origin"]!=source["origin"]:
                    raise ValueError("Inconsistent held endpoint")
                r["strict"]=source["strict"]
                r["prob"]=dict(source["p"])
                predictions.append(r["prob"])
            training_clock=[r for r in bank if r["clock"]==previous]
            fit(training_clock,rows,("slope8","slope16","count","dose_rank","dose_count",
                                     "shape","shape_dose","peer_count"),predictions,"historical_screen")
            for mode,subset in (("all",rows),("strict",[r for r in rows if r["strict"]])):
                if not subset:
                    continue
                refs=compare(subset)
                replicated=[]
                coef=tuple(map(np.asarray, frozen[screen][str(previous)]["models"]["slope16"]))
                for r in subset:
                    group=peers[r["plate"],r["line"],r["drug"],r["dose"]]
                    growth=replica_growth(group,r["well"],r["origin"])
                    if growth is not None:
                        blend=(growth+r["early"]+r["late"])/2
                        peer, mixed=apply_logit(coef, np.array([[growth],[blend]]))
                        replicated.append(dict(r,prob=dict(r["prob"],replica16=float(peer),self_and_replica16=float(mixed))))
                if replicated:
                    # Evaluate full-outcome references built on the same eligible panel, even when a peer
                    # supplying an early growth feature would itself fail the target's eligibility gate.
                    refs["live_replicas"]=report(replicated)
                # The deployed growth ordering can differ only at the training logit's clipped tails.
                # Confirm identical alert allocation on the evaluated wells including fractional ties.
                items=[]
                for i,r in enumerate(subset):
                    key=r["plate"],r["line"],r["drug"],r["dose"],r["well"]
                    t,y=curves[key]
                    items.append(dict(id=str(i),hours=t,counts=y))
                allocation=priorities(items,clock)
                hits=sum(r["event"]*a["review_fraction"] for r,a in zip(subset,allocation))
                overlap=budget_metrics([1/(1+np.exp(r["early"]+r["late"])) for r in subset],[r["event"] for r in subset])
                refs["deployed_triage"]=dict(true_flags=hits,average_precision=overlap["average_precision"],
                                            recall10=overlap["recall10"],precision10=overlap["precision10"])
                record[mode]=refs
        output_by_screen[screen]=by
    save(output,output_by_screen)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("raw","development","confirmation","frozen","output"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    audit(a.raw,a.development,a.confirmation,a.frozen,a.output)
