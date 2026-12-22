"""Forecast net MCF10A field or plate counts from a strictly time-limited observed trajectory."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from hms48_origin import ROLLING, TAGGED, source, visible_curve, workbook
from hms_vehicle_growth_data import digest
from lineage_clock import load, save

CAP=0.048253471692702714
LONDON=0.03436530904131201
NODES,WEIGHTS=np.polynomial.legendre.leggauss(32)
HMS_COLUMNS=["Assay Plate","Time Point (hr)","Assay Well","DrugName","Small Mol Concentration (uM)",
             "Total Control Cell Count","Total Cell Count After Treatment"]


def field_counts(tracks):
    frames=max(int(c.trace_end) for c in tracks)
    observed=np.zeros(frames,int)
    span=np.zeros(frames,int)
    for cell in tracks:
        first,last=int(cell.trace_start)-1,int(cell.trace_end)
        positions=np.asarray(cell.raw)
        if first<0 or positions.ndim!=2 or positions.shape[1]<2 or len(positions)<last or first>=last:
            raise ValueError("Invalid source frame span or positions")
        observed[first:last]+=np.all(np.isfinite(positions[first:last,:2]),axis=1)
        span[first:last]+=1
    return observed,span


def hms_curves(rows):
    treated=defaultdict(lambda:defaultdict(list))
    controls=defaultdict(set)
    wells=defaultdict(set)
    for plate,clock,well,drug,dose,vehicle,count in rows:
        t=float(clock)
        if drug=="-":
            controls[plate,t].add(float(vehicle))
        else:
            key=drug+"@"+format(float(dose),".8g")
            treated[plate,key,t][well].append(float(count))
            wells[plate,key].add(well)
    out=defaultdict(lambda:defaultdict(lambda:{"hours":[],"counts":[]}))
    for (plate,key,t),samples in sorted(treated.items()):
        if set(samples)!=wells[plate,key]:
            raise ValueError("Physical well list changes during a dose time course")
        curve=out[plate][key]
        curve["hours"].append(t)
        curve["counts"].append(float(np.mean([np.mean(v) for v in samples.values()])))
    for (plate,t),values in sorted(controls.items()):
        if len(values)!=1:
            raise ValueError("Conflicting published vehicle count")
        out[plate]["vehicle"]["hours"].append(t)
        out[plate]["vehicle"]["counts"].append(values.pop())
    return {k:dict(v) for k,v in out.items()}


def prepare(hms,min_raw):
    panels,hashes={},{}
    for record in ROLLING:
        path=source(hms,record)
        panels[record]=hms_curves(workbook(path,HMS_COLUMNS))
        if len(panels[record])!=2:
            raise ValueError("Missing Harvard technical plate")
        hashes[path.name]=digest(path)
    min_fields={}
    files=sorted(min_raw.glob("cellinfo_*.mat"))
    if len(files)!=8:
        raise ValueError("Expected both sites in all four Min wells")
    for path in files:
        tracks=loadmat(path,squeeze_me=True,struct_as_record=False,variable_names=["cells"])["cells"]
        measured,span=field_counts(tracks)
        min_fields[path.stem]={"hours":(np.arange(len(measured))/5).tolist(),
                               "counts":measured.tolist(),"span":span.tolist(),"tracks":len(tracks)}
        hashes[path.name]=digest(path)
    return {"Harvard":panels,"Min":min_fields,"sha256":hashes}


def prefix(times,counts,origin):
    t,c=np.asarray(times,float),np.asarray(counts,float)
    keep=t<=origin+1.e-9
    return t[keep],c[keep]


def forecasts(times,counts,targets):
    t,c,h=map(lambda v:np.asarray(v,dtype=float),(times,counts,targets))
    if t.ndim!=1 or c.shape!=t.shape or len(t)<3 or np.any(c<0) or np.any(np.diff(t)<=0) or np.any(h<=t[-1]) or not (
            np.all(np.isfinite(t)) and np.all(np.isfinite(c)) and np.all(np.isfinite(h))):
        raise ValueError("Supply at least three increasing, finite prefix hours, nonnegative counts and strictly future targets")
    # Constant half-count handles temporary zeros throughout interpolation, prediction and scoring.
    shift=c+.5
    log=np.log(shift)
    width=min(12.,(t[-1]-t[0])/2)
    boundaries=t[-1]-np.array([2.,1.,0.])*width
    early,recent=np.diff(np.interp(boundaries,t,log))/width
    slope=(recent-early)/width
    lag=h-t[-1]
    full=(log[-1]-log[0])/(t[-1]-t[0])
    low=np.exp(np.interp(boundaries[1],t,log))
    estimates={"persistence":np.full(len(h),shift[-1]),"full_exp":shift[-1]*np.exp(np.clip(lag*full,-150,150)),
               "recent_exp":shift[-1]*np.exp(np.clip(lag*recent,-150,150)),
               "full_linear":shift[-1]+lag*(shift[-1]-shift[0])/(t[-1]-t[0]),
               "recent_linear":shift[-1]+lag*(shift[-1]-low)/width,
               "Min_clock":shift[-1]*np.exp(lag*CAP),"London_clock":shift[-1]*np.exp(lag*LONDON),
               "recent_capped":shift[-1]*np.exp(lag*np.clip(recent,-CAP,CAP))}
    for label,half,trend,bound in (("damped12",12,slope,CAP),("damped6",6,slope,CAP),
            ("damped24",24,slope,CAP),("damped_uncapped",12,slope,np.inf),
            ("damped_down",12,min(0,slope),CAP)):
        tau=half/np.log(2)
        points=(NODES+1)*lag[:,None]/2
        # Recent is the interval average at its midpoint. Advance a half-window
        # to the origin, then exponentially damp the subsequent slope.
        rate=recent+trend*(width/2-tau*np.expm1(-points/tau))
        integrated=(np.clip(rate,-bound,bound)@WEIGHTS)*lag/2
        estimates[label]=shift[-1]*np.exp(np.clip(integrated,-150,150))
    return {k:np.maximum(v-.5,0.).tolist() for k,v in estimates.items()}


def tasks(panel):
    for rec,plate in sorted(panel["Harvard"].items()):
        for p,conditions in sorted(plate.items()):
            for name,curve in sorted(conditions.items()):
                for origin in (24,36,48,60,72):
                    yield ("Harvard",rec,p,name,origin,[origin+12,origin+24],curve)
    for field,curve in sorted(panel["Min"].items()):
        for origin,targets in ((12,[24]),(24,[36,48]),(36,[48])):
            yield ("Min",field.split("_")[1],field,"unsorted",origin,targets,curve)


def freeze(panel,fixed):
    from hms_growth_adaptive_selection import select_curve
    rate=np.mean(list(load(fixed)["fixed_hourly_rates"][TAGGED].values()))
    forecasts_by_curve={}
    for lab,rec,plate,condition,origin,targets,curve in tasks(panel):
        t,c=prefix(curve["hours"],curve["counts"],origin)
        if len(t)<3 or origin-t[-1]>3.5:
            continue
        pred=forecasts(t,c,targets)
        pred["history_selected"],weights=select_curve(t,c,targets)
        if lab=="Harvard" and condition=="vehicle":
            calibrated,_=visible_curve(t,c+.5,np.asarray(targets),rate)
            pred["fixed_visible"]=np.maximum(calibrated-.5,0).tolist()
        stamp="|".join(map(str,(lab,rec,plate,condition,origin)))
        forecasts_by_curve[stamp]={"anchor":float(c[-1]),"actual_origin":float(t[-1]),"targets":targets,"pred":pred,"history_weights":weights}
    return {"forecasts":forecasts_by_curve,"sha256":panel["sha256"],"fixed_sha256":digest(fixed)}


def at(curve,h,logarithmic=False):
    t=np.asarray(curve["hours"]); c=np.asarray(curve["counts"],float)
    i=np.searchsorted(t,h)
    if i<len(t) and abs(t[i]-h)<1e-9:
        return float(c[i])
    if i==0 or i==len(t) or h-t[i-1]>3.5 or t[i]-h>3.5:
        return None
    z=np.interp(h,t[i-1:i+1],np.log(c[i-1:i+1]+.5) if logarithmic else c[i-1:i+1])
    return float(np.exp(z)-.5 if logarithmic else z)


def peer_curves(panel,lab,record,condition):
    if lab=="Min":
        return [[c for f,c in panel[lab].items() if f.split("_")[1]==w] for w in ("1","2","3","4") if w!=record]
    donors=[]
    for name,plates in panel[lab].items():
        if name==record:
            continue
        matched=[]
        for plate in plates.values():
            if condition=="vehicle":
                matched.append(plate[condition])
                continue
            drug,dose=condition.rsplit("@",1)
            # The original assay concentrations are nominal rounded values.
            options=[v for k,v in plate.items() if k.startswith(drug+"@") and abs(float(k.rsplit("@",1)[1])/float(dose)-1)<=.01]
            if len(options)==1:
                matched.append(options[0])
        if len(matched)!=len(plates):
            return []
        donors.append(matched)
    return donors


def fold(curve,origin,target):
    a,b=at(curve,origin,True),at(curve,target)
    return (b+.5)/(a+.5) if a is not None and b is not None else None


def score(panel,frozen):
    from hms_growth_adaptive_selection import corrected_fold,recent_rate
    if panel["sha256"]!=frozen["sha256"]:
        raise ValueError("Changed receiving or donor release")
    rows=defaultdict(list)
    for stamp,reg in frozen["forecasts"].items():
        lab,rec,plate,key,origin=stamp.split("|")
        curves=panel[lab][rec][plate] if lab=="Harvard" else None
        curve=curves[key] if curves is not None else panel["Min"][plate]
        donors=peer_curves(panel,lab,rec,key)
        receiver_rate=recent_rate(curve,reg["actual_origin"])
        for i,target in enumerate(reg["targets"]):
            y=at(curve,target)
            if y is None:
                continue
            p={k:v[i] for k,v in reg["pred"].items()}
            fl=[[fold(c,reg["actual_origin"],target) for c in group] for group in donors]
            if fl and all(None not in g for g in fl):
                p["matched_peers"]=max(0.,(reg["anchor"]+.5)*np.exp(np.mean([np.mean(np.log(g)) for g in fl]))-.5)
            adjusted=[[corrected_fold(c,reg["actual_origin"],target,receiver_rate) for c in group] for group in donors]
            if adjusted and all(None not in g for g in adjusted):
                p["adjusted_peers"]=max(0.,(reg["anchor"]+.5)*np.exp(np.mean([np.mean(np.log(g)) for g in adjusted]))-.5)
            if lab=="Harvard" and key!="vehicle":
                f=fold(curves["vehicle"],reg["actual_origin"],target)
                if f is not None:
                    p["same_run_vehicle"]=max(0.,(reg["anchor"]+.5)*f-.5)
            idx="|".join(map(str,(lab,rec,key,origin,target)))
            rows[idx].append({"site":plate,"observed":y,"pred":p})
    averages={}
    incomplete={}
    for idx,sites in rows.items():
        if len(sites)!=2 or len({v["site"] for v in sites})!=2:
            incomplete[idx]=[v["site"] for v in sites]
            continue
        y=float(np.mean([s["observed"] for s in sites]))
        pred={m:float(np.mean([s["pred"][m] for s in sites])) for m in set.intersection(*(set(s["pred"]) for s in sites))}
        averages[idx]={"sites":sites,"observed":y,"predicted":pred,
                       "signed_log2":{m:float(np.log2((v+.5)/(y+.5))) for m,v in pred.items()}}
    groups=defaultdict(list)
    for stamp,record in averages.items():
        lab,run,condition,origin,target=stamp.split("|")
        arm="treated" if "@" in condition else condition
        groups["|".join((lab,arm,origin,target))].append((run,condition.split("@")[0],record))
    summary={}
    for group,records in groups.items():
        per_method={}
        for m in sorted({k for _,_,r in records for k in r["predicted"]}):
            by_record=defaultdict(lambda:defaultdict(list))
            for run,drug,r in records:
                if m in r["signed_log2"]:
                    by_record[run][drug].append(abs(r["signed_log2"][m]))
            avg={run:float(np.mean([np.mean(values) for values in drugs.values()])) for run,drugs in by_record.items()}
            per_method[m]={"log2_mae":float(np.mean(list(avg.values()))),"by_record":avg,
                           "n":sum(len(v) for drugs in by_record.values() for v in drugs.values())}
        summary[group]=per_method
    return {"outcomes":averages,"summary":summary,"incomplete_site_pairs":incomplete}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    for stage,keys in (("prepare",("hms","min_raw","out")),("freeze",("panel","fixed","out")),("score",("panel","frozen","out"))):
        spec=sub.add_parser(stage)
        for key in keys:
            spec.add_argument(key,type=Path)
    args=cli.parse_args()
    if args.stage=="prepare":
        payload=prepare(args.hms,args.min_raw)
    elif args.stage=="freeze":
        payload=freeze(load(args.panel),args.fixed)
    else:
        payload=score(load(args.panel),load(args.frozen))
        payload["frozen_sha256"]=digest(args.frozen)
    save(args.out,payload)
