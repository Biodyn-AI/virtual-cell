"""Project the second day of MCF10A field counts using an independent phase clock."""
import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize

from lineage_clock import load, save


@lru_cache(maxsize=1)
def araujo_cycles():
    """Independent published MCF10A G1/S/G2/M marginal durations in hours."""
    means = np.array([4.04, 8.97, 6.52, .80])
    sd = np.array([1.78, 1.63, 1.99, 6.4/60])
    draws = np.random.default_rng(747).gamma((means/sd)**2, sd**2/means, size=(32768, 4))
    return np.sort(draws.sum(axis=1))


def stage_hazard(cycle_times, ages, dt, born):
    """Conditional chance of division in the next interval given age or observation age."""
    samples = np.asarray(cycle_times, dtype=float)
    a = np.asarray(ages, dtype=float)
    rate = brentq(lambda r: np.exp(-r*samples).mean()-.5, 1.e-9, 5.)
    cutoff = len(samples)
    tail_weight = np.r_[np.cumsum(np.exp(-rate*samples)[::-1])[::-1], 0.]
    def survivors(age):
        ix = np.searchsorted(samples, age, side="right")
        if born:
            return (cutoff-ix)/cutoff
        # For an asynchronous growing population, the age of a surviving
        # cell is weighted by exp(-r*age). Integrate this over cycles T>age.
        return np.maximum(0., (cutoff-ix-np.exp(rate*age)*tail_weight[ix])/cutoff)
    pre, post = survivors(a), survivors(a+dt)
    prob = np.full_like(a, -np.expm1(-rate*dt))
    np.divide(pre-post, pre, out=prob, where=pre>1.e-10)
    return np.clip(prob, 0, 1)


def history(field):
    times = np.asarray(field["hours"], dtype=float)
    if times[0] != 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Expected increasing hours from zero")
    sites = [set() for _ in times]
    frame = {}
    for t, cell, *_ in field["spots"]:
        if cell in frame:
            raise ValueError("Repeated spot identifier")
        frame[cell] = t
        sites[t].add(cell)
    if [len(s) for s in sites] != list(field["counts"]):
        raise ValueError("Spots disagree with prefix census")
    parent, child = defaultdict(set), defaultdict(set)
    for src, dst in field["edges"]:
        if frame[src]+1 == frame[dst]:
            parent[dst].add(src)
            child[src].add(dst)
    live = {i:(False, 0.) for i in sites[0]}
    observed = defaultdict(list)
    for i, (left, right) in enumerate(zip(times, times[1:])):
        duration = right-left
        observed["ages"].append(list(live.values()))
        next_live = {}
        divisions = exits = 0
        for cell, (born, age) in live.items():
            following = child[cell]
            if len(following) in (1, 2) and all(len(parent[dst])==1 for dst in following):
                if len(following)==2:
                    divisions += 1
                    next_live.update((dst, (True, 0.)) for dst in following)
                else:
                    next_live[next(iter(following))] = (born, age+duration)
            else:
                exits += 1
        entering = sites[i+1]-set(next_live)
        next_live.update((dst, (False, 0.)) for dst in entering)
        if len(next_live)-len(live) != divisions + len(entering)-exits:
            raise ValueError("Tracked field count failed conservation")
        observed["division"].append(divisions)
        observed["exits"].append(exits)
        observed["entries"].append(len(entering))
        live = next_live
    return {"hours":times, "counts":np.asarray(field["counts"],dtype=float), "ages":observed["ages"],
            "present":list(live.values()), **{k:np.asarray(observed[k]) for k in ("division","exits","entries")}}


@lru_cache(maxsize=256)
def step_table(dt, bins):
    return np.array([stage_hazard(araujo_cycles(), np.arange(bins)*.25, dt, known) for known in (False, True)])


def age_vectors(obs, ix, dt):
    ages = obs["ages"][ix]
    if not ages:
        return np.zeros(0)
    known, age = np.array(ages).T
    clock = step_table(float(np.round(dt,8)), int(np.ceil(max(age)/.25))+2)
    return clock[known.astype(int), np.rint(age/.25).astype(int)]


def exposures(obs, anchor_count=None):
    counts = obs["counts"]
    origin_count = counts[-1] if anchor_count is None else anchor_count
    if origin_count<=0:
        raise ValueError("24 h normalizing field count must be positive")
    return [(count/origin_count-1, age_vectors(obs, ix, dt), events)
            for ix,(dt,count,events) in enumerate(zip(np.diff(obs["hours"]),counts,obs["division"]))]


def fit(fields, fixed_slope=None):
    """Fields have separate rate multipliers and share a density coefficient."""
    n = len(fields)
    def objective(pars):
        b = pars[-1] if fixed_slope is None else fixed_slope
        loss = np.dot(pars[:n], pars[:n])/2 + (b*b/2 if fixed_slope is None else 0)
        for a, rows in zip(pars, fields):
            for relative_density, probs, events in rows:
                expected = np.minimum(1, np.exp(np.clip(a-b*relative_density,-8,8))*probs).sum()
                loss += expected-events*np.log(max(expected,1.e-9))
        return loss
    bounds = [(-4,4)]*n + ([(0,4)] if fixed_slope is None else [])
    start = np.zeros(len(bounds))
    ans = minimize(objective, start, method="L-BFGS-B", bounds=bounds)
    if not ans.success and np.linalg.norm(ans.jac, ord=np.inf) > 1.e-3:
        raise ValueError("Division density fit failed: "+ans.message)
    return np.exp(ans.x[:n]), float(ans.x[-1] if fixed_slope is None else fixed_slope)


def project(initial, risk, step, future_hours, multiplier, slope, exit_probability, arrivals):
    """Track expected counts by birth status and elapsed age at the sampling step."""
    live = np.array(initial, dtype=float)
    n0 = live.sum()
    if n0<=0:
        raise ValueError("Empty starting population")
    history_counts = [n0]
    for _ in range(int(np.ceil(max(future_hours)/step))):
        factor = multiplier*np.exp(np.clip(-slope*(live.sum()/n0-1), -8, 8))
        births = live*np.minimum(1, risk*factor)
        survivors = (live-births)*(1-exit_probability)
        future = np.zeros_like(live)
        future[:,1:] = survivors[:,:-1]
        future[:,-1] += survivors[:,-1]
        future[1,0] = 2*births.sum()
        future[0,0] = arrivals
        live = future
        history_counts.append(live.sum())
    return np.interp(future_hours, np.arange(len(history_counts))*step, history_counts)


def forecast(obs, enrolled, donor_slope=None):
    t, n = obs["hours"], obs["counts"]
    if abs(t[-1]-24)>1.e-6:
        raise ValueError("Expected an exact 24 h prefix")
    future = np.asarray(enrolled)-24.
    step = .25
    bins = int(np.ceil(max(enrolled)/step))+4
    initial = np.zeros((2,bins))
    for born,a in obs["present"]:
        initial[int(born), int(round(a/step))] += 1
    risk = step_table(step,bins)
    rows = exposures(obs)
    mult, slope = fit([rows])
    scalar, _ = fit([rows], 0.)
    dt = np.diff(t)
    # Convert censored field exits to a rate per observed cell-hour; treat
    # diffuse track ingress as an absolute number per field-hour.
    risk_time = np.dot(n[:-1]-obs["division"],dt)
    exit_rate = obs["exits"].sum()/max(risk_time,1.e-12)
    loss = -np.expm1(-step*exit_rate)
    ingress = obs["entries"].sum()/t[-1]*step
    exposure_hours = np.dot(n[:-1],dt)
    # Give a memoryless model the same density fit as the stage model. Its
    # baseline is the stable growth rate of the published Araujo stage law.
    stable_rate = float(brentq(lambda r:np.exp(-r*araujo_cycles()).mean()-.5, .00001, 1))
    constant_rows = [(rel, np.full(len(probs), -np.expm1(-stable_rate*span)), events)
                     for (rel,probs,events),span in zip(rows,dt)]
    memoryless_multiplier,memoryless_slope = fit([constant_rows])
    constant_risk = np.full_like(risk, -np.expm1(-step*stable_rate))
    empirical = np.full_like(risk, -np.expm1(-step*obs["division"].sum()/max(exposure_hours,1.e-12)))
    div_slow = np.sqrt((1.38/3.53)*(.66/3.10))
    frac_net = (np.log([137/102,363/311])/21.5)/(np.log([102/43,311/125])/24.)
    slowdown = np.sqrt(np.prod(frac_net))
    first_log = np.log(n[-1]/max(n[0],.5))/24
    recent_n = np.interp(12,t,n)
    predictions = {
        "persistence":np.full(len(future),n[-1]), "full_day_exponential":n[-1]*np.exp(first_log*future),
        "recent_12h_exponential":n[-1]*(n[-1]/max(.5,recent_n))**(future/12),
        "linear":np.maximum(0,n[-1]+(n[-1]-n[0])*future/24),
        "CTC_net_slowdown":n[-1]*np.exp(slowdown*first_log*future)}
    for name,table,scale,b,ex,ent in [
            ("Araujo_prefix_density_flows",risk,mult[0],slope,loss,ingress),
            ("Araujo_prefix_density_closed",risk,mult[0],slope,0,0),
            ("Araujo_raw_flows",risk,1.,0.,loss,ingress),
            ("Araujo_prefix_rate_flows",risk,scalar[0],0.,loss,ingress),
            ("Araujo_CTC_division_slowdown",risk,scalar[0]*div_slow,0.,loss,ingress),
            ("empirical_prefix_flows",empirical,1.,0.,loss,ingress),
            ("memoryless_prefix_density_flows",constant_risk,memoryless_multiplier[0],memoryless_slope,loss,ingress)]:

        predictions[name]=project(initial,table,step,future,scale,b,ex,ent)
    if donor_slope is not None:
        adjusted,_=fit([rows],donor_slope)
        predictions["Araujo_other_well_density_flows"]=project(initial,risk,step,future,adjusted[0],donor_slope,loss,ingress)
    return {"predictions":{k:v.tolist() for k,v in predictions.items()},
            "diagnostics":{"N24":n[-1],"division_events":int(obs["division"].sum()),
                           "prefix_ingress":int(obs["entries"].sum()),"prefix_exits":int(obs["exits"].sum()),
                           "rate_multiplier":mult[0],"density_slope":slope,"other_well_slope":donor_slope,
                           "CTC_division_slowdown":div_slow,"CTC_net_slowdown":slowdown}}


def run(path):
    prefix = load(path)
    hours = prefix["target_hours"]
    fields = prefix["fields"]
    if any(f["hours"][-1] > 24.00001 for f in fields.values()):
        raise ValueError("Source exposes post-cutoff observations")
    histories = {name:history(field) for name,field in fields.items()}
    groups = {name:field["group_id"] for name,field in fields.items()}
    rows = {name:exposures(h) for name,h in histories.items()}
    strata = {name:(groups[name],field["magnification"]) for name,field in fields.items()}
    slopes = {}
    for group, magnification in set(strata.values()):
        # Other wells must also have the same acquisition/illumination condition.
        donors = [r for name,r in rows.items() if group and groups[name] and groups[name]!=group
                  and fields[name]["magnification"]==magnification]
        slopes[group,magnification] = fit(donors)[1] if donors else None
    return {"source_sha256":sha256(path.read_bytes()).hexdigest(),"model_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "primary":"Araujo_prefix_density_flows","target_hours":hours,"groups":groups,
            "fields":{name:forecast(h,hours,slopes[strata[name]]) for name,h in histories.items()}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    save(args.output,run(args.prefix))
    print(sha256(args.output.read_bytes()).hexdigest())
