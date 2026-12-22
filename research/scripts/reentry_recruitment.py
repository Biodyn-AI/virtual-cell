"""Distributed mitogen-driven recruitment, commitment delay and population phase occupancy."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.special import expit, gammainc

from rb_phase_min_drug import read_gz


LOW, HIGH = 2.18, 84.56


def activity_time(hours, activation):
    activation = np.asarray(activation,dtype=float)
    if activation.shape != np.shape(hours) or not np.isfinite(activation).all() or np.any(activation<0):
        raise ValueError("Expected one nonnegative finite activity per clock")
    return cumulative_trapezoid(activation,hours,initial=0.)


def gamma_cdf(clock, shape, mean):
    return gammainc(shape,np.maximum(clock,0.)*shape/mean)


def stage_samples(folder):
    from fit_pip3_a66_transfer import workbook_cells
    from lineage_clock import MCF,read_movie
    from lineage_clock_phase import episodes,fit_laws
    obs = defaultdict(list)
    for name in MCF:
        for stage,values in episodes(read_movie(folder/(name+".csv.gz"))).items():
            obs[stage].extend(values)
    # The two mammary movies contain no fully observed G1 exit from a known
    # phase entry. Use the published independent mammary G1 mean and SD here.
    available = {stage:v for stage,v in obs.items() if any(e for t,e in v)}
    laws = fit_laws(available)["gamma"]
    if "G1" not in laws:
        g1_mean_frames, g1_sd_frames = 4.04*12, 1.78*12
        laws["G1"] = {"kind":"gamma","shape":(g1_mean_frames/g1_sd_frames)**2,
                      "scale":g1_sd_frames**2/g1_mean_frames}
    rng = np.random.default_rng(747)
    mcf = np.column_stack([rng.gamma(laws[k]["shape"],laws[k]["scale"]/12,4096) for k in ("G1","S","G2","M")])
    # The source uses 10 minute frames for RPE. Keep intact donor-cell cycles.
    cells = workbook_cells(folder/"chao-fig1.xlsx","RPE")
    if [cells[c+"1"] for c in "DEFGH"] != ["birth","S starts","S end","M starts","cytokinesis"]:
        raise ValueError("Unexpected RPE source")
    rpe = []
    for i in range(2,272):
        row = [cells.get(c+str(i)) for c in "DEFGH"]
        if all(isinstance(v,(float,int)) for v in row):
            stages=np.diff(row)/6
            if min(stages)>0:
                rpe.append(stages)
    if len(rpe)<70:
        raise ValueError("Insufficient complete donor cycles")
    return {"MCF10A":mcf,"RPE1":np.array(rpe)}, {"MCF_fit":laws,"MCF_observed_intervals":{k:len(v) for k,v in obs.items()},
                                                 "RPE_complete_cycles":len(rpe)}


def phase_percentages(hours, first_entry, stages, recurring=True):
    """Renew a cohort of S entrants with two daughters per completed mitosis."""
    hours = np.asarray(hours,dtype=float)
    step = hours[1]-hours[0]
    first_entry = np.asarray(first_entry,dtype=float)
    stages = np.asarray(stages,dtype=float)
    if (step <= 0 or hours[0] != 0 or not np.allclose(np.diff(hours),step) or np.any(stages<=0)
            or stages.ndim!=2 or stages.shape[1]!=4 or first_entry.shape!=hours.shape
            or np.min(np.diff(first_entry))< -1.e-8 or np.min(first_entry)<0 or np.max(first_entry)>1+1.e-8):
        raise ValueError("Invalid time grid, phase durations or cumulative first entry")
    # Round to nearest grid bin, retaining at least one bin per biological phase.
    g,s,g2,m = np.maximum(1,np.rint(stages/step)).astype(int).T
    bins = len(hours)
    def mass(x):
        return np.bincount(x,minlength=bins)[:bins]/len(x)
    division, recurrence = mass(s+g2+m),mass(s+g2+m+g)
    entry = np.diff(np.r_[0.,first_entry]).clip(0)
    if recurring:
        # An entrant at bin i contributes daughters only at later bins. Propagating
        # forward implements the finite discrete renewal equation exactly.
        for i in range(bins-1):
            entry[i+1:] += 2*entry[i]*recurrence[1:bins-i]
    def conv(dist):
        return np.convolve(entry,dist)[:bins]
    division_events = np.cumsum(conv(division))
    population = 1+division_events
    past_s, past_g2, past_m = [np.cumsum(mass(x)) for x in (s,s+g2,s+g2+m)]
    s_phase = 100*conv(1-past_s)/population
    g2m = 100*conv(past_s-past_m)/population
    pulse = round(.5/step)
    # Include cells just leaving S over the final 30 minute labeling interval.
    pulse_survival = 1-np.cumsum(mass(s+pulse))
    return {"S":s_phase,"S_pulse_30m":100*conv(pulse_survival)/population,
            "G1":100-s_phase-g2m,"G2M":g2m,"M":100*conv(past_g2-past_m)/population,
            "S_G2":100*conv(1-past_g2)/population,
            "cumulative_label":100*(1-(1-first_entry)/population),"population_fold":population}


def logistic_curve(clock, center, width):
    y=expit((clock-center)/width)
    start=expit(-center/width)
    return (y-start)/(1-start)


def interpolated(clock, times, fractions, last, final_value):
    x=np.r_[0.,times,last]
    y=np.maximum.accumulate(np.clip(np.r_[0.,fractions,final_value],0,1))
    return PchipInterpolator(x,y)(np.clip(clock,0,last))


def fit_recruitment(hours, times, targets, donor_activity, recipient_activity):
    """Fit on Kim donor clocks only and transfer the same thresholds to both media."""
    target = (targets-LOW)/(HIGH-LOW)
    out,params = {},{}
    media = {"Kim":donor_activity,"conventional":recipient_activity}
    for name in ("native_gamma","clock_gamma","clock_logistic"):
        donor_clock = activity_time(hours,donor_activity) if name=="native_gamma" else hours
        fn = logistic_curve if name=="clock_logistic" else gamma_cdf
        start = [12.,2.] if name=="clock_logistic" else [8.,np.interp(12.,hours,donor_clock)]
        bounds = ([1.,.1],[60.,20.]) if name=="clock_logistic" else ([.25,.05],[100.,80.])
        fit=least_squares(lambda p:np.interp(times,hours,fn(donor_clock,*p))-target,start,bounds=bounds)
        params[name]=fit.x.tolist()
        out[name]={k:fn(activity_time(hours,a) if name=="native_gamma" else hours,*fit.x) for k,a in media.items()}
    fit_curve=interpolated(hours,times,target,24.,1.)
    x=np.clip(hours/24,0,1)
    for name,curve in (("kim_pchip",fit_curve),("fixed_quintic",x**3*(10-15*x+6*x*x))):
        out[name]={k:curve for k in media}
    return out,params


def prepare(results, phase_folder):
    frozen=read_gz(results/"rb_phase_refeed_frozen.json.gz")
    minrun=read_gz(results/"rb_phase_min_frozen.json.gz")
    training=json.loads((results/"rb_phase_refeed_validation.json").read_text())
    s=training["markers"]
    measured_hours=np.asarray(s["hours"])
    y=np.asarray(s["percent"])
    hours=np.arange(0.,72.25,.25)
    native_hrs=np.asarray(frozen["hours"])
    conventional=np.asarray(minrun["curves"]["release"]["pRBpp"])[minrun["hours"].index(48):]
    literal=np.array(frozen["native_literal"]["pRBpp"])
    scale=conventional[-1]-conventional[0]
    def normalized(raw):
        return np.maximum(0.,(np.interp(hours,native_hrs,raw)-raw[0])/scale)
    donor,held=normalized(literal),normalized(conventional)
    curves,parameters=fit_recruitment(hours,measured_hours,y,donor,held)
    old={}
    for name,source in (("Kim","literal_20ug/Min"),("conventional","conventional_20ng/Min")):
        pct=np.interp(hours,native_hrs,frozen["predicted"][source])
        old[name]=np.maximum.accumulate(np.clip((pct-LOW)/(HIGH-LOW),0.,1.))
    curves["old_observer_running_max"]=old
    # These are distinguishable grey inactive-APC/C marker centers in Fig. 1C.
    # Same left percent axis as the green symbols, full-resolution image pixels.
    apc_hours=np.arange(8,19.)
    centers=np.array([611,609,608,611,599,583,543,412,374,376,349])
    apc_obs=(623.5-centers)/(623.5-215.5)*80
    apc_floor=3.
    goal=(apc_obs-apc_floor)/(HIGH-apc_floor)
    cohort={}
    for name,by_media in curves.items():
        def delayed(v,p):
            delta=np.diff(np.r_[0.,v])
            return np.convolve(delta,gamma_cdf(hours,*p))[:len(hours)]
        def error(p):
            return np.interp(apc_hours,hours,delayed(by_media["Kim"],p))-goal
        lag=least_squares(error,[4.,3.],bounds=([.25,.25],[60.,20.]))
        parameters[name+"/transit_gamma"]=lag.x.tolist()
        shift=least_squares(lambda p: np.interp(apc_hours-p[0],hours,by_media["Kim"],left=0)*p[1]-goal,
                            [3.,.85],bounds=([0.,.1],[15.,1.]))
        parameters[name+"/lag_and_amplitude"]=shift.x.tolist()
        for medium,v in by_media.items():
            cohort[medium,name]=delayed(v,lag.x)*HIGH/100
            cohort[medium,name+"_lag_amplitude"]=np.interp(hours-shift.x[0],hours,v,left=0)*shift.x[1]*HIGH/100
    # Direct CDFs fitted to the same S-proximal donor assay are strong alternatives.
    logistic=least_squares(lambda p:logistic_curve(apc_hours,*p)-goal,[16.,1.5],bounds=([5.,.1],[40.,15.]))
    parameters["direct_APC_logistic"]=logistic.x.tolist()
    direct={"direct_APC_logistic":logistic_curve(hours,*logistic.x),
            "direct_APC_PCHIP":interpolated(hours,apc_hours,goal,24.,1.),
            "direct_APC_plateau":interpolated(hours,apc_hours,goal,24.,goal[-1])}
    for medium in ("Kim","conventional"):
        for name,v in direct.items():
            cohort[medium,name]=v*HIGH/100
    samples, sample_info=stage_samples(phase_folder)
    keep=np.arange(0,len(hours),2)
    phase={}
    for (medium,name),cdf in cohort.items():
        if medium!="conventional":
            continue
        for line,stages in samples.items():
            calculated=phase_percentages(hours,cdf,stages)
            phase[line+"/"+name]={k:v[keep].tolist() for k,v in calculated.items()}
    for line,stages in samples.items():
        out=phase_percentages(hours,cohort["conventional","native_gamma"],stages,recurring=False)
        phase[line+"/native_gamma_first_cycle"]={k:v[keep].tolist() for k,v in out.items()}
    pp=lambda x:(LOW+(HIGH-LOW)*x)
    cv={}
    for offset in (0,1):
        train=np.arange(len(y))%2==offset
        model,_=fit_recruitment(hours,measured_hours[train],y[train],donor,held)
        for name,v in model.items():
            pred=np.interp(measured_hours[~train],hours,pp(v["Kim"]))
            cv.setdefault(name,[]).extend(np.abs(pred-y[~train]).tolist())
    files=[results/"rb_phase_refeed_frozen.json.gz",results/"rb_phase_min_frozen.json.gz",
           results/"rb_phase_refeed_validation.json",phase_folder/"chao-fig1.xlsx",Path(__file__),
           *sorted(phase_folder.glob("MCF10A*5min.csv.gz"))]
    return {"hours":hours[keep].tolist(),"primary":"native_gamma","parameters":parameters,
            "phase":phase,"donor_phase_information":sample_info,
            "crossfit_pRB_mae_pp":{k:float(np.mean(v)) for k,v in cv.items()},
            "kim_apc_hours":apc_hours.tolist(),"kim_apc_observed":apc_obs.tolist(),
            "apc_entry":{"/".join(k):(v[keep]*100).tolist() for k,v in cohort.items()},
            "pRB":{med+"/"+name:pp(x[keep]).tolist() for name,c in curves.items() for med,x in c.items()},
            "unmonotonized_original":{k:np.interp(hours[keep],native_hrs,frozen["predicted"][v]).tolist()
                                      for k,v in (("Kim","literal_20ug/Min"),("conventional","conventional_20ng/Min"))},
            "input_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("results","phase_sources","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.output.write_bytes(gzip.compress(json.dumps(prepare(a.results,a.phase_sources),sort_keys=True,allow_nan=False).encode(),mtime=0))
