"""Transfer cycling and arrested pRB distributions with a donor-only dose calibration."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from hms48_source import FIXED, archive_rows
from lineage_clock import load, save
from rb_external_min import fields
from rb_independent_division import digest
from rb_independent_epitope import SOURCE_SHA
from rb_response_model import curves, response
from rb_response_score import transfer_floor
from rb_time_transfer import HASHES

QUANTILES = np.array([.10, .25, .50, .75, .90])
DOSES = np.array([.01, .031623, .1, .31623, 1., 3.1623, 10.])


def ordered(x, w):
    idx = np.argsort(x, kind="stable")
    x, w = np.asarray(x)[idx], np.asarray(w)[idx]
    active = w > 0
    x, w = x[active], w[active]
    return x, w / w.sum()


def distribution(wells):
    if not len(wells) or any(not len(w) or not np.isfinite(w).all() for w in wells):
        raise ValueError("Every source well needs finite observations")
    return ordered(np.concatenate(wells), np.concatenate([np.full(len(w), 1./len(w)) for w in wells]))


def cdf(state, landmarks):
    x, w = state
    return np.r_[0, np.cumsum(w)][np.searchsorted(x, landmarks, side="right")]


def quantiles(state, q=QUANTILES):
    x, w = state
    cumulative = np.cumsum(w, dtype=np.longdouble)
    target = np.asarray(q) * cumulative[-1]
    idx = np.searchsorted(cumulative, target - 1e-14).clip(0, len(x)-1)
    tie = (abs(cumulative[idx] - target) < 1e-14) & (idx + 1 < len(x))
    return np.where(tie, (x[idx] + x[np.minimum(idx+1, len(x)-1)]) / 2, x[idx])


def mixed(low, high, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("Mixing fraction must be in [0,1]")
    return ordered(np.r_[low[0], high[0]], np.r_[(1-fraction)*low[1], fraction*high[1]])


def mixture_fraction(treated, low, high):
    landmarks = quantiles(mixed(low, high, .5), np.arange(1, 100)/100)
    diff = cdf(high, landmarks) - cdf(low, landmarks)
    norm = diff @ diff
    if norm < 1e-12:
        raise ValueError("Indistinguishable reference states")
    return float(np.clip(diff @ (cdf(treated, landmarks) - cdf(low, landmarks))/norm, 0., 1.))


def anchors(fold, saturated):
    return np.clip((np.asarray(fold) - saturated)/(1. - saturated), 0., 1.)


def gate(vehicle):
    x, w = vehicle
    low, high = quantiles(vehicle, [.001, .999])
    mass, edges = np.histogram(np.clip(x, low, high), bins=256, range=(low, high), weights=w)
    centers = .5*(edges[:-1]+edges[1:])
    partial = np.cumsum(mass)[:-1]
    first = np.cumsum(mass * centers)[:-1]
    valid = (partial > 0) & (partial < 1 - 1e-12)
    split = np.zeros_like(partial)
    split[valid] = (first[valid] - partial[valid] * np.dot(mass, centers)) ** 2 / (partial[valid]*(1-partial[valid]))
    return float(np.mean(edges[1:-1][split == max(split)]))


def read_harvard(raw, hour, drugs):
    acc, screen = FIXED[hour]
    if digest(raw/f"LDS-{acc}.tar.gz") != HASHES[hour]:
        raise ValueError("Unexpected Harvard raw plate")
    grouped = defaultdict(lambda: defaultdict(list))
    for row in archive_rows(raw, acc, screen):
        if row["DrugName"] in drugs:
            grouped[row["DrugName"], float(row["Conc"])][row["well"]].append(float(row["Cy3_0002"]))
    return {k:[np.log2(np.maximum(w, 1.)) for w in wells.values()] for k, wells in grouped.items()}


def source_wells(raw, site, name):
    if site == "Min":
        folder = {"vehicle":"Control", "MEKi":"Meki", "withdrawal":"SerumStarvation", "palbo":"CDK46i"}[name]
        wells, _ = fields(raw/"min"/folder)
        return [np.concatenate(parts) for parts in wells.values()]
    if site != "Cornwell":
        raise ValueError(site)
    from openpyxl import load_workbook
    if digest(raw/"cornwell.xlsx") != SOURCE_SHA:
        raise ValueError("Changed Cornwell release")
    col, header = {"vehicle":(3,"DMSO"), "withdrawal":(6,"Mitogen Removal"),
                   "MEKi":(9,"MEKi"), "palbo":(12,"CDK4/6i")}[name]
    book = load_workbook(raw/"cornwell.xlsx", read_only=True, data_only=True)
    try:
        ws = book["Fig. 1d"]
        if ws.cell(5,col-1).value != header or ws.cell(6,col).value != "Log2(p-Rb)":
            raise ValueError("Wrong Cornwell arm or channel")
        vals = [v[0] for v in ws.iter_rows(min_row=7,min_col=col,max_col=col,values_only=True) if v[0] is not None]
        if len(vals) != 2001:
            raise ValueError("Wrong Cornwell arm length")
        return [np.array(vals)]
    finally:
        book.close()


def features(drug, cutoff, reference):
    x, w = drug
    state_medians = {}
    for label, mask in (("low", x <= cutoff), ("high", x > cutoff)):
        state_medians[label] = float(quantiles(ordered(x[mask],w[mask]),[.5])[0] - reference) if mask.any() else None
    return {"quantiles": (quantiles(drug)-reference).tolist(), "high": float(1-cdf(drug,[cutoff])[0]),
            "conditional_log2_medians": state_medians}


def average_features(per):
    # A physical well is the replication unit. Pooling cells would weight large wells more heavily.
    return {"quantiles":np.log2(np.mean(np.exp2([v["quantiles"] for v in per]), axis=0)).tolist(),
            "high":float(np.mean([v["high"] for v in per])), "per_well":per}


def summarize(wells, cutoff, reference):
    return average_features([features(distribution([w]),cutoff,reference) for w in wells])


def reference_level(wells):
    return float(np.log2(np.mean([np.exp2(np.median(w)) for w in wells])))


def weight_model(method, par, dose, grid):
    parameters = {"log_scale":par[0], "slope":par[1] if len(par)>1 else 1.}
    technique = "native_scale" if method == "native" else "occupancy"
    readings = np.exp2(response(technique,parameters,np.r_[dose,10.],grid,0.,None))
    return anchors(readings[:-1],readings[-1])


def calibrate(raw, prior):
    labelled = read_harvard(raw,24,{"DMSO","Palbociclib"})
    high_wells = labelled["DMSO", 0.]
    high, low = distribution(high_wells), distribution(labelled["Palbociclib",10.])
    cutoff, level = gate(high), reference_level(high_wells)
    weights, measures, local_coordinates = [], {}, {}
    qlo, qhi = quantiles(low), quantiles(high)
    for dose in DOSES:
        wells = labelled["Palbociclib",dose]
        current = distribution(wells)
        weights.append(mixture_fraction(current,low,high))
        measures[str(dose)] = summarize(wells,cutoff,level)
        local_coordinates[str(dose)] = np.clip((quantiles(current)-qlo)/(qhi-qlo),0,1).tolist()
    grids = curves(load(prior/"rb_response_native.json.gz"))
    fits = {}
    for method, start in (("native",[-1.]),("occupancy",[-1.]),("hill",[-1.,1.])):
        bounds = ([-3.,.25],[2.,4.]) if len(start) == 2 else ([-3.],[2.])
        fitted = least_squares(lambda par:weight_model(method,par,DOSES,grids[24])-weights,start,bounds=bounds)
        if not fitted.success:
            raise ValueError("Mixture-weight dose calibration failed")
        fits[method] = fitted.x.tolist()
    return {"weights": weights, "fits":fits, "donor_measurements":measures, "quantile_coordinates":local_coordinates,
            "vehicle":features(high,cutoff,level),"low":features(low,cutoff,level)}


def interpolate_doses(dose, values):
    return float(np.interp(np.log10(dose),np.log10(DOSES),values))


def forecast(raw, prior):
    base = calibrate(raw,prior)
    grids = curves(load(prior/"rb_response_native.json.gz"))
    fitted = load(prior/"rb_response_frozen.json.gz")
    original = fitted["all_doses"]["forecasts"]["48"]
    zhang = json.loads((prior/"rb_phase_total_validation.json").read_text())["series"]["Zhang/MCF10A"]
    change = np.log2(zhang["observed"][1]/zhang["observed"][0])
    hms = read_harvard(raw,48,{"DMSO","Trametinib"})
    largest = max(d for g,d in hms if g=="Trametinib")
    out = {}
    for site, doses in (("Harvard", DOSES),("Min",[1.]),("Cornwell",[3.])):
        weights = {str(d):{m:float(weight_model(m,p,[d],grids[48])[0]) for m,p in base["fits"].items()} for d in doses}
        wells = hms["DMSO",0.] if site=="Harvard" else source_wells(raw,site,"vehicle")
        vehicle = distribution(wells)
        level, cutoff = reference_level(wells), gate(vehicle)
        well_states = [distribution([v]) for v in wells]
        q5 = np.mean([np.exp2(np.quantile(v,.05)) for v in wells])/np.exp2(level)
        site_results = {}
        for name in (["MEKi"] if site=="Harvard" else ["MEKi","withdrawal"]):
            arrested_wells = hms["Trametinib",largest] if site=="Harvard" else source_wells(raw,site,name)
            arrested = distribution(arrested_wells)
            low_states = [distribution([v]) for v in arrested_wells]
            for dose in doses:
                tag = str(dose)
                methods = site_results.setdefault(tag, {})
                weight = dict(weights[tag], measured=interpolate_doses(dose,base["weights"]), complete=0., vehicle=1.)
                for method,w in weight.items():
                    per = [features(mixed(low,high,w),cutoff,level) for low in low_states for high in well_states]
                    methods[name+"/"+method] = average_features(per)
                positions = [interpolate_doses(dose,[base["quantile_coordinates"][str(d)][j] for d in DOSES]) for j in range(5)]
                methods[name+"/quantile_map"] = {"quantiles":(quantiles(arrested)+positions*(quantiles(vehicle)-quantiles(arrested))-level).tolist()}
                if name != "MEKi":
                    continue
                qv = np.array(summarize(wells,cutoff,level)["quantiles"])+level
                donor_quant = np.array([interpolate_doses(dose,[base["donor_measurements"][str(d)]["quantiles"][j] for d in DOSES]) for j in range(5)])
                methods["harvard24"] = {"quantiles":donor_quant.tolist(),"high":interpolate_doses(dose,[base["donor_measurements"][str(d)]["high"] for d in DOSES])}
                methods["harvard24_quantile_vehicle"] = {"quantiles":(donor_quant-np.array(base["vehicle"]["quantiles"])+qv-level).tolist()}
                for parent in ("native_floor","native_scale","hill","unit_hill","occupancy"):
                    shift = original[str(float(dose))][parent]
                    for label, extra in (("",0.),("_total_RB",change*min(1.,(dose/(.011+dose))/(1/1.011)))):
                        methods["bulk/"+parent+label] = summarize([w+shift+extra for w in wells],cutoff,level)
                for parent in ("native_vehicle_floor","hill_vehicle_floor"):
                    shift=transfer_floor(original[str(float(dose))][parent],fitted["vehicle_quantiles"]["0.05"],q5)
                    methods["bulk/"+parent] = summarize([w+shift for w in wells],cutoff,level)
        out[site] = {"forecasts":site_results, "gate":cutoff, "vehicle_level":level, "weights":weights}
    return {"calibration":base,"sites":out,"total_RB_48_over_24":float(np.exp2(change)),
            "harvard_48h_trametinib_um":largest,"harvard_round":2,"quantile_levels":QUANTILES.tolist()}


def score(raw, sealed):
    samples = read_harvard(raw,48,{"Palbociclib"})
    comparisons = {}
    for site,s in sealed["sites"].items():
        scored={}
        for tag, predictions in s["forecasts"].items():
            dose=float(tag)
            target=samples["Palbociclib",dose] if site=="Harvard" else source_wells(raw,site,"palbo")
            outcome=summarize(target,s["gate"],s["vehicle_level"])
            scored[tag]={"observed":outcome,"forecasts":dict(predictions)}
        comparisons[site]=scored
    for site, group in comparisons.items():
        for tag, row in group.items():
            for other, studies in comparisons.items():
                if other!=site:
                    nearest=min(studies,key=lambda d:abs(np.log(float(d)/float(tag))))
                    row["forecasts"]["peer/"+other]=studies[nearest]["observed"]
            y=row["observed"]
            scores={}
            for method, predicted in row["forecasts"].items():
                errors=np.abs(np.array(y["quantiles"])-predicted["quantiles"])
                scores[method]={"median_log2":float(errors[2]),"distribution_log2":float(np.mean(errors))}
                if "high" in predicted:
                    scores[method]["high_pp"]=100*abs(y["high"]-predicted["high"])
            row["scores"]=scores
    return comparisons


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","score"))
    for k in ("raw","reference","out"):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    if a.stage=="score" and digest(a.reference)!="23c16e984f2e3822a1cd109ea8ded9ab455a82eb4bd391bbccedfd1ec0f8e032":
        cli.error("Unexpected frozen forecasts")
    report=forecast(a.raw,a.reference) if a.stage=="freeze" else score(a.raw,load(a.reference))
    if a.stage=="score":
        report={"forecast_sha256":digest(a.reference),"studies":report}
    save(a.out,report)
