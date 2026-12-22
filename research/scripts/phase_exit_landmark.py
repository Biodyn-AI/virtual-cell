"""Predict confirmed exit using phase at treatment and independent competing clocks."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.special import expit,logit

from cdk2_exit_benchmark import design,prevalence,published,summary
from cdk2_exit_source import ARMS,PRIMARY,SHEETS,SOURCE_SHA,TRAIN_HOURS,paired_cells,rolling,timed_rows
from lineage_clock import load,save
from phase_exit_challenge import grid,workbook
from rb_independent_division import digest
from rb_inheritance_transfer import equal_weights
from rb_lineage_division import coefficients

FRESH=(3.6,9.6,15.6)
MODELS=("two_windows","cdk_phase","both_phase","cdk_race","both_race")


def run_state(active,available):
    if not len(active) or not available[-1] or not active[-1]:
        return 0.,0,0
    breaks=np.flatnonzero(~(active&available))
    start=int(breaks[-1]+1) if len(breaks) else 0
    n=len(active)-start
    if n<3:
        return 0.,0,0
    return (n-1)/5.,1,int(start==0 or not available[start-1])


def phase_ages(cdk,apc,first):
    cdk=np.asarray(cdk,float)[first:61]
    apc=np.asarray(apc,float)[first:61]
    level=rolling(cdk,0)
    # Shifting the masked channel by one allows genuine zero APC/C readings
    # through the same visibility/three-sample median as the DHB reporter.
    masked=np.where((cdk>0)&np.isfinite(cdk)&(apc>=0),apc+1,np.nan)
    phase=rolling(masked,0)-1.
    return dict(cdk=run_state(level>.7,np.isfinite(level)),apc=run_state(phase<=.2,np.isfinite(phase)))


def conditional_race(m,mw,e,ew,s,elapsed):
    """Conditional exit incidence while both timers still exceed the landmark."""
    alive_m=mw[m>s+elapsed].sum()
    alive_e=ew[e>elapsed].sum()
    if alive_m*alive_e<=1e-12:
        return None
    relevant=(e>elapsed)&(e<=elapsed+6)
    tail=np.r_[np.cumsum(mw[::-1])[::-1],0.]
    survives=tail[np.searchsorted(m,s+e[relevant],side="right")]
    return float(np.clip(np.dot(ew[relevant],survives)/(alive_m*alive_e),0,1))


def timer_input(phase,hour,race):
    age,active,left_censored=phase
    # A phase duration is measured only when the transition into it was seen.
    # For all other cells the raw calculation falls back to the donor rate.
    risk=race(age,hour) if active and not left_censored else None
    return [0. if risk is None else risk,int(risk is None)]


def independent_timer(raw):
    """Return the conditional timing function from the independently measured clocks."""
    ref=workbook(raw,11)
    try:
        r=list(ref["Fig. 2e"].values)
        def law(j):
            return grid(*zip(*[(t,y) for t,y in zip(r[6][4:],r[j][4:]) if isinstance(t,(int,float)) and isinstance(y,(int,float))]))
        m,mw=law(7);e,ew=law(8)
    finally:ref.close()
    @lru_cache(maxsize=None)
    def race(s,h):
        return conditional_race(m,mw,e,ew,s,h)
    return race


def prepare(raw,paired):
    if digest(paired)!=SOURCE_SHA:raise ValueError("Unexpected ED3 cohort")
    race=independent_timer(raw)
    book=load_workbook(paired,read_only=True,data_only=True)
    groups={};audit={}
    try:
        for arm,sheet in zip(ARMS,SHEETS):
            rows=[];audit[arm]=dict(cells=0,exits=0,last_frame=0,after_hour_22=0)
            for ident,birth,mit,ex,cdk,apc in paired_cells(book,sheet):
                audit[arm]["cells"]+=1
                if ex is not None:
                    audit[arm]["exits"]+=1
                    audit[arm]["last_frame"]+=int(np.isclose(ex,29.2))
                    audit[arm]["after_hour_22"]+=int(ex>22)
                visible=timed_rows(arm,ident,birth,mit,ex,cdk,apc,TRAIN_HOURS+FRESH+PRIMARY)
                if not visible:continue
                ends=phase_ages(cdk,apc,round((birth+12)*5))
                for row in visible:
                    for marker,phase in ends.items():
                        row[marker+"_phase"]=phase
                        row[marker+"_race"]=timer_input(phase,row["hour"],race)
                rows.extend(visible)
            groups[arm]=rows
    finally:book.close()
    return dict(groups=groups,audit=audit)


def matrix(rows,method,mixed):
    x=design(rows,"two_windows","timed",mixed)
    if method=="two_windows":return x
    clocks=np.array([r["hour"] for r in rows])/12.
    cols=[x]
    for marker in (("cdk","apc") if method.startswith("both") else ("cdk",)):
        v=np.array([r[marker+"_phase"] for r in rows])
        v[:,0]/=6
        cols.extend([v,v*clocks[:,None]])
        if method.endswith("race"):
            risk,missing=np.array([r[marker+"_race"] for r in rows]).T
            cols.extend([logit(np.clip(risk,.001,.999))/4,missing])
    return np.column_stack(cols)


def freeze(source):
    fits={}
    for arm in ARMS:
        donor=[r for group,rs in source["groups"].items() if group!=arm for r in rs if r["hour"] in TRAIN_HOURS]
        mixed=len({r["active"] for r in donor})>1
        y=np.array([r["exit"] for r in donor])
        fits[arm]=dict(mixed=mixed,beta={k:coefficients(matrix(donor,k,mixed),y,equal_weights(donor),False) for k in MODELS})
    return fits


def score(source,fits,old_donors,old):
    all_scores={}
    for arm,rs in source["groups"].items():
        arms={}
        donor=[r for group,others in source["groups"].items() if group!=arm for r in others if r["hour"] in TRAIN_HOURS]
        for name,clocks in (("fresh",FRESH),("prior",PRIMARY)):
            rows=[r for r in rs if r["hour"] in clocks]
            fitted=fits[arm]
            p={k:expit(matrix(rows,k,fitted["mixed"])@b) for k,b in fitted["beta"].items()}
            p["other_arm_rate"]=prevalence(donor,rows,"timed")
            # Beyond the independent timer distribution the conditional probability
            # is undefined. Use the same training-only rate as the clock control.
            p["raw_clock_race_with_fallback"]=np.array([
                baseline if r["apc_race"][1] else r["apc_race"][0]
                for r,baseline in zip(rows,p["other_arm_rate"])])
            p.update(published(rows,old_donors,old,arm))
            observed=np.array([r["exit"] for r in rows])
            times=np.array([r["hour"] for r in rows])
            oracle={t:observed[times==t].mean() for t in clocks}
            p["receiver_frequency"]=np.array([oracle[t] for t in times])
            arms[name]=dict(cells=len({r["id"] for r in rows}),metrics=summary(rows,p,"hour"),
                witnessed_phase={key:sum(r[key+"_phase"][1] and not r[key+"_phase"][2] for r in rows) for key in ("cdk","apc")},
                support_missing=sum(r["apc_race"][1] for r in rows))
        all_scores[arm]=arms
    return dict(arms=all_scores,source_events=source["audit"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    for op,keys in (("prepare",("raw","paired","output")),("freeze",("source","output")),
                    ("score",("source","fit","donors","prior","output"))):
        cmd=sub.add_parser(op)
        for key in keys:cmd.add_argument(key,type=Path)
        if op=="score":cmd.add_argument("--sha256",required=True)
    a=cli.parse_args()
    if a.stage=="prepare":out=prepare(a.raw,a.paired)
    elif a.stage=="freeze":out=dict(source_sha256=digest(a.source),fits=freeze(load(a.source)))
    else:
        fitted=load(a.fit);old=load(a.prior)
        if digest(a.fit)!=a.sha256 or fitted["source_sha256"]!=digest(a.source) or old["donor_sha256"]!=digest(a.donors):
            cli.error("Frozen fit or donor checksums differ")
        out=score(load(a.source),fitted["fits"],load(a.donors),old)
        out["fit_sha256"]=a.sha256
    save(a.output,out)
