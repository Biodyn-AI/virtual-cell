"""Calibrate first-day visibility and transport tagged MCF10A growth between two Harvard assays."""
import argparse
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.optimize import least_squares

from hms_vehicle_growth import euler_lotka
from hms_vehicle_growth_data import digest
from lfct_growth_model import araujo_cycles
from lineage_clock import load, save


FIXED = ("20278", "20279", "20280")
ROLLING = ("20309", "20310", "20311")
TAGGED = "51124-1"
TARGETS = np.array([30., 36., 42., 48.])


def source(folder, number):
    path, = folder.glob("Screen"+number+"_*.xlsx")
    return path


def workbook(path, selected):
    """Yield only requested columns from the XML sheet; outcome-free calibration omits endpoint columns."""
    with ZipFile(path) as archive:
        words = ["".join(item.itertext()) for item in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        with archive.open("xl/worksheets/sheet3.xml") as stream:
            columns = None
            for _, row in ET.iterparse(stream, events=("end",)):
                if not row.tag.endswith("}row"):
                    continue
                cells = {c.get("r").rstrip("0123456789"):c for c in row}
                def value(key):
                    item = cells.get(key)
                    if item is None:
                        return ""
                    literal=item.findtext("{*}v","")
                    return words[int(literal)] if item.get("t")=="s" else literal
                if columns is None:
                    names = {value(k):k for k in cells}
                    columns = [names[k] for k in selected]
                else:
                    yield [value(k) for k in columns]
                row.clear()


def fixed_table(folder, endpoint=False):
    out={}
    for number in FIXED:
        values=defaultdict(set)
        field="Total Control Cell Count" if endpoint else "Total Cell Count Before Treatment"
        for cell,plate,count in workbook(source(folder,number), ["Cell","Assay Plate",field]):
            values[(cell,plate)].add(float(count))
        out[number]={}
        for cell in sorted({c for c,_ in values}):
            by_plate=[sorted(v) for (c,_),v in sorted(values.items()) if c==cell]
            if len(by_plate)!=2 or any(len(v)!=1 for v in by_plate):
                raise ValueError(f"Expected one published control per technical plate: {number} {cell}")
            out[number][cell]={"technical_plates":[v[0] for v in by_plate],"count":float(np.mean(by_plate))}
    return out


def visible_curve(times, counts, target, rate, half_time=12., max_amplitude=None):
    times,counts,target = map(lambda v:np.asarray(v,dtype=float), (times,counts,target))
    if not len(times) or len(counts)!=len(times) or np.any(counts<=0) or np.any(np.diff(times)<=0):
        raise ValueError("Expected positive counts over increasing observation times")
    dt=times-times[0]
    kernel=-np.expm1(-dt*np.log(2)/half_time)
    log_excess=np.log(counts/counts[0])-rate*dt
    # Predict from the literal latest observation rather than a fitted level.
    if max_amplitude == 0 or kernel @ log_excess <= 0:
        amp=0.
    else:
        upper=np.inf if max_amplitude is None else max_amplitude
        amp=float(least_squares(lambda a:np.log1p(a*kernel)-log_excess,
                   [min(1.,upper)],bounds=(0.,upper),gtol=1e-13,ftol=1e-13,xtol=1e-13).x[0])
    scale=(1+amp*(-np.expm1(-(target-times[0])*np.log(2)/half_time)))/(1+amp*kernel[-1])
    return counts[-1]*np.exp(rate*(target-times[-1]))*scale,amp


def trailing_rate(times,counts,window):
    times=np.asarray(times); counts=np.asarray(counts)
    start=max(times[0],times[-1]-window)
    return float((np.log(counts[-1])-np.interp(start,times,np.log(counts)))/(times[-1]-start))


def excess(before,after):
    return float(max(0.,after-2*before)/after) if after>0 else 0.


def make_predictions(times,counts,rate,origin_name="London"):
    t,c=map(np.asarray,(times,counts))
    if np.any(c<=0):
        raise ValueError("Expected positive series")
    d=TARGETS-t[-1]
    curves={"constant":np.full_like(TARGETS,c[-1]),"full_early_exp":c[-1]*np.exp(d*trailing_rate(t,c,t[-1]-t[0])),
            origin_name:c[-1]*np.exp(d*rate)}
    for span in (6,12):
        curves[f"trailing_{span}_exp"]=c[-1]*np.exp(d*trailing_rate(t,c,span))
    curves["trailing_12_linear"]=np.maximum(.01,c[-1]+d*(c[-1]-np.interp(t[-1]-12,t,c))/12)
    fits={}
    for label,hr,r,cap in [(origin_name+"_visible",12,rate,None),(origin_name+"_vis6",6,rate,None),
                            (origin_name+"_vis24",24,rate,None),("seed_capped",12,rate,max(0,750/c[0]-1)),("visible_only",12,0,None)]:
        curves[label],fits[label]=visible_curve(t,c,TARGETS,r,hr,cap)
    return {k:v.tolist() for k,v in curves.items()},fits


def freezing(fixed, results):
    base=fixed_table(fixed)
    prefixes=load(results/"hms_vehicle_growth_prefix.json.gz")["recordings"]
    ref48=load(results/"hms_vehicle_growth_observed48.json.gz")["recordings"]
    ref72=load(results/"hms_vehicle_growth_observed72.json.gz")["recordings"]
    rate=euler_lotka(araujo_cycles())
    models={}
    rates={"London":rate}
    for label in ("rolling24_48","rolling48_72","rolling_first_72"):
        estimates=[]
        for key,prefix in prefixes.items():
            y48,y72=ref48[key]["observed"][-1],ref72[key]["observed"][-1]
            first,last=prefix["hours"][0],prefix["hours"][-1]
            if label=="rolling24_48": q=np.log(y48/prefix["counts"][-1])/(48-last)
            elif label=="rolling48_72": q=np.log(y72/y48)/24
            else: q=np.log(y72/prefix["counts"][0])/(72-first)
            estimates.append(float(q))
        rates[label]=float(np.mean(estimates))
    rates["constant"]=0.
    for number,stocks in base.items():
        models[number]={stock:{k:record["count"]*np.exp(72*r) for k,r in rates.items()} for stock,record in stocks.items()}
    by_study={}
    for key,prefix in prefixes.items():
        forecasts,amps=make_predictions(prefix["hours"],prefix["counts"],rate)
        by_study[key]={"forecasts":forecasts,"amplitudes":amps}
    return {"fixed_sha256":{number:digest(source(fixed,number)) for number in FIXED},"baselines":base,
            "fixed_predictions":models,"hourly_growth_rates":rates,"rolling":by_study}


def score_arrays(truth,pred):
    error=np.log2(np.array(pred)/np.array(truth))
    return {"predicted":np.asarray(pred).tolist(),"signed_log2":error.tolist(),
            "mae":float(np.mean(abs(error))),"final_mae":float(np.mean(abs(error[:,-1]))) if error.ndim==2 else float(np.mean(abs(error)))}


def cross_assay(fixed,results,locked,expected):
    if digest(locked)!=expected:
        raise ValueError("Frozen inputs changed")
    frozen=load(locked)
    if any(digest(source(fixed,n))!=frozen["fixed_sha256"][n] for n in FIXED):
        raise ValueError("Fixed workbook changed")
    end=fixed_table(fixed,True)
    base=frozen["baselines"]
    rates={stock:{n:float(np.log(end[n][stock]["count"]/base[n][stock]["count"])/72) for n in FIXED} for stock in base[FIXED[0]]}
    stock_scores={}
    for stock in rates:
        truth=[end[n][stock]["count"] for n in FIXED]
        pred={k:[frozen["fixed_predictions"][n][stock][k] for n in FIXED] for k in frozen["hourly_growth_rates"]}
        pred["other_fixed_same_stock"]=[base[n][stock]["count"]*np.exp(72*np.mean([r for j,r in rates[stock].items() if j!=n])) for n in FIXED]
        pred["same_batch_other_stocks"]=[base[n][stock]["count"]*np.exp(72*np.mean([v[n] for s,v in rates.items() if s!=stock])) for n in FIXED]
        stock_scores[stock]={k:score_arrays(truth,v) for k,v in pred.items()}
    prefixes=load(results/"hms_vehicle_growth_prefix.json.gz")["recordings"]
    outcome=load(results/"hms_vehicle_growth_observed48.json.gz")["recordings"]
    hms_scores=load(results/"hms_vehicle_growth_score48.json.gz")["methods"]
    pred=defaultdict(list)
    for i,n in enumerate(ROLLING):
        for k,v in frozen["rolling"][n]["forecasts"].items(): pred[k].append(v)
        for k in ("HMS_other_two_held_origin","half_external_half_own_log_rate"):
            pred[k].append(hms_scores[k]["predictions"][i])
        for name,source_rates in (("tagged_fixed",list(rates[TAGGED].values())),
                                  ("parental_fixed",[v for stock,group in rates.items() if stock!=TAGGED for v in group.values()])):
            forecasts,_=make_predictions(prefixes[n]["hours"],prefixes[n]["counts"],np.mean(source_rates),name)
            for k in (name,name+"_visible"):pred[k].append(forecasts[k])
    truth=[outcome[n]["observed"] for n in ROLLING]
    return {"forecast_sha256":expected,"fresh_fixed_counts":end,"fixed_hourly_rates":rates,
            "fixed_scores":stock_scores,"rolling_scores":{k:score_arrays(truth,v) for k,v in pred.items()}}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("freeze","score"))
    for key in ("raw","results","output"):cli.add_argument(key,type=Path)
    cli.add_argument("--locked",type=Path);cli.add_argument("--sha256")
    args=cli.parse_args()
    payload=freezing(args.raw,args.results) if args.mode=="freeze" else cross_assay(args.raw,args.results,args.locked,args.sha256)
    save(args.output,payload)
    print(digest(args.output))
