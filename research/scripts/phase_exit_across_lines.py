"""Transfer phase-specific CDK4/6-inhibition exit risks across four human cell lines."""
import argparse
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.special import expit, logit

from daughter_reporter_source import SOURCE_SHA
from lineage_clock import load,save
from phase_exit_challenge import digest,grid,race,weighted_q,workbook
from phase_exit_challenge_degron import original

LINES=("MCF10A","MCF7","U2OS","RPE1")


def anchor(curve,early):
    logits=logit(np.clip(curve,.005,.995))
    return expit(logits-logits[0]+logit(np.clip(early,.005,.995)))


def peers(observations,held):
    return np.mean([np.nanmean(replicates,axis=0) for k,replicates in observations.items() if k!=held],axis=0)


def phase_forecast(observations,line,phase_hours,early=None):
    if not np.isfinite(phase_hours) or not 0<=phase_hours<=10:
        raise ValueError("Supported ages since measured S-phase entry are 0 to 10 hours")
    if line not in observations and line!="unseen":
        raise ValueError("Specify a reference line or unseen")
    curve=peers(observations,line)
    if early is not None:
        if not np.isfinite(early) or not 0<=early<=1:
            raise ValueError("Supply the independent zero-hour exit fraction as a probability")
        curve=anchor(curve,early)
    return dict(line=line,phase_hours=phase_hours,reference_lines=sorted(set(observations)-{line}),
                endpoint="eventual recorded exit following CDK4/6 inhibition",
                exit_probability=float(np.interp(phase_hours,np.arange(11),curve)))


def clocks(raw):
    books=[workbook(raw,11),workbook(raw,12),original(raw)]
    try:
        hist=list(books[0]['Fig. 2e'].values)
        def distribution(row):
            return grid(*zip(*[(t,y) for t,y in zip(hist[6][4:],hist[row][4:])
                               if isinstance(t,(int,float)) and isinstance(y,(int,float))]))
        mitosis,mw=distribution(7)
        exit_time,ew=distribution(8)
        references={r[2]:(float(r[3]),np.mean([x for x in r[5:] if isinstance(x,(int,float))]))
                    for r in books[1]['Fig. 3l'].iter_rows(min_row=6,max_row=8,values_only=True)}
        retinal=np.array([(a,d) for a,d in books[2]['ED Fig. 10e'].iter_rows(min_row=7,min_col=3,max_col=4,values_only=True)
                          if isinstance(a,(float,int)) and isinstance(d,(float,int))])
        if len(retinal)!=280: raise ValueError("Unexpected size of RPE control cohort")
        out={}
        for line in LINES:
            half,measured=references.get(line,references["MCF10A"])
            ratios={"shared":1.,"half_life":half/references["MCF10A"][0],"exit_time":measured/references["MCF10A"][1]}
            forecasts={}
            for key,scale in ratios.items():
                et=exit_time*scale
                median=weighted_q(et,ew,.5)
                forecasts[key]=[race(mitosis,mw,et,ew,h) for h in range(11)]
                forecasts[key+"_threshold"]=[race(mitosis,mw,np.array([median]),np.ones(1),h) for h in range(11)]
                if line=="RPE1":
                    # Apply a Gaussian one-hour phase window to the control cells.
                    probs=np.r_[0.,np.cumsum(ew)][np.searchsorted(et,retinal[:,1],side="left")]
                    forecasts[key+"_retinal"]=[float(np.average(probs,weights=np.exp(-.5*(retinal[:,0]-h)**2))) for h in range(11)]
            out[line]={"scales":ratios,"own_timing":line in references,"forecasts":forecasts}
        return out
    finally:
        for book in books:book.close()


def outcomes(path):
    if digest(path)!=SOURCE_SHA:raise ValueError("Unexpected original ED3 workbook")
    book=load_workbook(path,read_only=True,data_only=True)
    observations={}
    try:
        for line,panel,nrep in zip(LINES,"bcde",(3,3,3,5)):
            table=list(book["ED Fig. 3"+panel].values)
            label=next(i for i,r in enumerate(table) if 'CDK4/6i' in r)
            col=table[label].index("CDK4/6i")
            phase=table[label].index("Time since S phase start to treatment (hrs)")
            rows=[(r[phase],r[col:col+nrep]) for r in table[label+1:] if isinstance(r[phase],(int,float))]
            if [t for t,_ in rows]!=list(range(11)):raise ValueError(f"{line} phase bins differ")
            values=np.array([v for _,v in rows],dtype=float).T/100.
            if np.nanmin(values)<0 or np.nanmax(values)>1 or not np.isfinite(values).any(axis=0).all():
                raise ValueError("Invalid replicate percentages")
            observations[line]=values
    finally:
        book.close()
    return observations


def error(forecast,y):
    return float(100*np.nanmean(abs(forecast-y)))


def score(timers,observations):
    out={}
    for line,replicates in observations.items():
        target=np.nanmean(replicates,axis=0)
        external=peers(observations,line)
        curves={k:np.asarray(v) for k,v in timers[line]["forecasts"].items()}
        curves.update(phase_peers=external,constant_peers=np.full_like(external,external.mean()))
        if line!="MCF10A":curves["mammary_phase"]=np.nanmean(observations["MCF10A"],axis=0)
        result={}
        for k,curve in curves.items():
            adjusted=anchor(curve,target[0])
            held=[error(anchor(curve,np.nanmean(np.delete(replicates[:,0],i)))[1:],r[1:]) for i,r in enumerate(replicates)]
            result[k]=dict(transfer_mae=error(curve,target),anchored_mae=error(adjusted[1:],target[1:]),
                           held_replicate_mae=float(np.mean(held)),forecast=curve.tolist(),anchored=adjusted.tolist())
        out[line]=dict(methods=result,observed=target.tolist(),replicate_n=np.isfinite(replicates).sum(0).tolist(),
                       replicates=[[float(v) if np.isfinite(v) else None for v in row] for row in replicates])
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    for name,args in (("freeze",("raw","output")),("score",("workbook","fit","output"))):
        cmd=sub.add_parser(name)
        for arg in args:cmd.add_argument(arg,type=Path)
        if name=="score":cmd.add_argument("--sha256",required=True)
    cmd=sub.add_parser("predict")
    cmd.add_argument("workbook",type=Path,help="Hash-checked study workbook with phase-binned donor percentages")
    cmd.add_argument("--line",choices=(*LINES,"unseen"),required=True)
    cmd.add_argument("--phase-hours",type=float,required=True)
    cmd.add_argument("--early-exit-fraction",type=float)
    a=cli.parse_args()
    if a.stage=="predict":
        try:
            print(json.dumps(phase_forecast(outcomes(a.workbook),a.line,a.phase_hours,a.early_exit_fraction),indent=2))
        except ValueError as exc:cli.error(str(exc))
        raise SystemExit(0)
    if a.stage=="freeze":
        result=clocks(a.raw)
    else:
        if digest(a.fit)!=a.sha256:cli.error("Incorrect frozen timings")
        result=dict(fit_sha256=a.sha256,workbook_sha256=digest(a.workbook),lines=score(load(a.fit),outcomes(a.workbook)))
    save(a.output,result)
