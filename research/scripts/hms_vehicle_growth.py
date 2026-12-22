"""Transfer MCF10A growth clocks from two laboratories to first-day HMS vehicle counts."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from lfct_growth_model import araujo_cycles
from lineage_clock import load, save


def euler_lotka(cycles):
    """Growth exponent of binary-dividing cells with a distributed cycle duration."""
    return brentq(lambda r: 2*np.mean(np.exp(-r*cycles))-1, 1.e-10, 2.)


def recipient_models(times,counts,targets,stage_rate):
    times, counts, targets = map(lambda v:np.asarray(v,dtype=float),(times,counts,targets))
    if (len(times)<2 or counts.shape!=times.shape or max(times)>24.000001 or np.any(counts<=0)
            or np.any(np.diff(times)<=0) or min(targets)<=times[-1]):
        raise ValueError("Expected strictly first-day positive counts and future target hours")
    t=times-times[0]
    lag=targets-times[-1]
    log_rate=np.log(counts[-1]/counts[0])/t[-1]
    recent_start=max(times[0],times[-1]-12)
    recent_log=np.interp(recent_start,times,np.log(counts))
    recent_rate=(np.log(counts[-1])-recent_log)/(times[-1]-recent_start)
    fit_slope=np.polyfit(t,np.log(counts),1)[0]
    # Mix nondividing and exponentially growing founders. The fitted quantity
    # is the fraction at first observation; descendants dilute the other pool.
    def mixture(q,elapsed):
        return 1+q*np.expm1(stage_rate*elapsed)
    def residual(q):
        return np.mean((np.log(mixture(q,t))-np.log(counts/counts[0]))**2)
    all_q=minimize_scalar(residual,bounds=(0.,1.),method="bounded",options={"xatol":1.e-12}).x
    end_q=np.clip((counts[-1]/counts[0]-1)/np.expm1(stage_rate*t[-1]),0,1)
    # Include both exact endpoints in the bounded fit.
    all_q=min((0.,all_q,1.),key=residual)
    def project_fraction(q):
        return counts[-1]*mixture(q,t[-1]+lag)/mixture(q,t[-1])
    return {"persistence":np.full_like(lag,counts[-1]),"first_day_exponential":counts[-1]*np.exp(log_rate*lag),
            "recent_12h_exponential":counts[-1]*np.exp(recent_rate*lag),
            "all_first_day_log_slope":counts[-1]*np.exp(fit_slope*lag),
            "first_day_linear":np.maximum(0.,counts[-1]+(counts[-1]-counts[0])*lag/t[-1]),
            "Araujo_stable_growth":counts[-1]*np.exp(stage_rate*lag),
            "initial_cycling_mixture":project_fraction(all_q),"endpoint_cycling_mixture":project_fraction(end_q)}


def other_recordings(recipient, counts, fold_by_recording):
    """Transfer the median log growth of all *other* recordings to this anchor."""
    donors = np.array([v for k,v in fold_by_recording.items() if k!=recipient])
    if not len(donors) or np.any(donors<=0):
        raise ValueError("At least one other positive growth curve is required")
    return np.asarray(counts)*np.exp(np.median(np.log(donors),axis=0))


def interpolate_log(query,t,n):
    t,n=np.asarray(t),np.asarray(n)
    if min(query) < t[0]-1.e-6 or max(query)>t[-1]+3:
        raise ValueError("Donor time extrapolation exceeds the registered window")
    result=np.interp(query,t,np.log(n))
    after=np.maximum(0,np.asarray(query)-t[-1])
    daily_rate=(np.log(n[-1])-np.interp(t[-1]-24,t,np.log(n)))/24
    return result+daily_rate*after


def transfer(recording,targets,donor,locked_phase,added,stage_rate):
    t,n=map(np.asarray,(recording["hours"],recording["counts"]))
    forecast=recipient_models(t,n,targets,stage_rate)
    origin=t[-1]
    lag=targets-origin
    initial_rates=[]
    actual=[]
    predicted=[]
    for name,field in donor["fields"].items():
        clocks,counts=field["hours"],field["counts"]
        if min(counts)<=0:
            raise ValueError("Nonpositive donor count")
        log_at=interpolate_log(np.r_[origin,targets],clocks,counts)
        actual.append(log_at[1:]-log_at[0])
        daily=interpolate_log([0,24],clocks,counts)
        initial_rates.append((daily[1]-daily[0])/24)
        # Attach the earlier frozen LFCT forecasts to the observed field through
        # 24h. This permits an HMS origin just before 24h without a new fit.
        late=locked_phase["fields"][name]["predictions"]["Araujo_prefix_density_closed"]
        xs=np.r_[np.array(clocks)[np.array(clocks)<=24],locked_phase["target_hours"]]
        ys=np.r_[np.array(counts)[np.array(clocks)<=24],late]
        phase=interpolate_log(np.r_[origin,targets],xs,ys)
        predicted.append(phase[1:]-phase[0])
    initial_rates=np.array(initial_rates)
    empirical=np.array(actual)
    middle=np.median(empirical,axis=0)
    own_rate=np.log(n[-1]/n[0])/(t[-1]-t[0])
    forecast["Clemson_six_observed"]=n[-1]*np.exp(middle)
    forecast["Clemson_six_phase_forecast"]=n[-1]*np.exp(np.median(predicted,axis=0))
    extra=next(iter(added["fields"].values()))
    curve=interpolate_log(np.r_[origin,targets],extra["hours"],extra["counts"])
    forecast["Clemson_seven_observed"]=n[-1]*np.exp(np.median(np.vstack([empirical,curve[1:]-curve[0]]),axis=0))
    valid=initial_rates>0
    multiplier=np.median(empirical[valid]/(lag*initial_rates[valid,None]),axis=0)
    forecast["Clemson_relative_rate"]=n[-1]*np.exp(lag*own_rate*multiplier)
    forecast["Clemson_rate_difference"]=n[-1]*np.exp(lag*own_rate+np.median(empirical-lag*initial_rates[:,None],axis=0))
    forecast["half_external_half_own_log_rate"]=n[-1]*np.exp(.5*(middle+lag*own_rate))
    forecast["Araujo_mean_cycle_rate"]=n[-1]*2**(lag/araujo_cycles().mean())
    fit_info={"first_clock":float(t[0]),"anchor_hour":float(origin),"anchor_count":float(n[-1]),
              "prefix_log_rate_per_h":float(own_rate),"published_asynchronous_log_rate_per_h":float(stage_rate)}
    for label in ("initial_cycling_mixture","endpoint_cycling_mixture"):
        # Fraction of the population cycling now versus at the first measurement.
        # This is an effective fitted fraction; HMS supplies no direct phase label.
        q_now = np.clip((forecast[label][0]/n[-1]-1)/np.expm1(stage_rate*lag[0]), 0, 1)
        dilution = np.exp(stage_rate*(t[-1]-t[0]))
        fit_info[label+"_anchor_fraction"] = float(q_now)
        fit_info[label+"_first_fraction"] = float(q_now/(dilution*(1-q_now)+q_now))
    return {"predictions":{k:v.tolist() for k,v in forecast.items()},"diagnostics":fit_info}


def run(prefix, folder):
    paths=[folder/x for x in ("lfct_counts_observed.json.gz","lfct_growth_model_frozen.json.gz","lfct_a1_counts_observed.json.gz")]
    donor,phase,a1=map(load,paths)
    if len(donor["fields"])!=6 or len(a1["fields"])!=1 or set(donor["fields"])!=set(phase["fields"]):
        raise ValueError("Unexpected Clemson study registration")
    source=load(prefix)
    targets=np.array(source["target_hours"],dtype=float)
    stable=euler_lotka(araujo_cycles())
    return {"target_hours":targets.tolist(),"primary":["Clemson_six_observed","Araujo_stable_growth"],
            "sources":{p.name:sha256(p.read_bytes()).hexdigest() for p in [prefix,*paths,Path(__file__),Path(__file__).with_name("lfct_growth_model.py")]},
            "recordings":{k:transfer(rec,targets,donor,phase,a1,stable) for k,rec in source["recordings"].items()}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("prefix","result_folder","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    save(args.output,run(args.prefix,args.result_folder))
    print(sha256(args.output.read_bytes()).hexdigest())
