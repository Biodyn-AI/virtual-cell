"""Study 647. Historical assays evaluated only after numerical issuance."""
import argparse
import csv
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from vhcell import glycolysis_minute_reference_v1 as core

ROOT = Path(__file__).resolve().parents[1]
PLAN = "a5c55081067dfd86665d455b2bcc18213d1d19a9ab855e61dbbc64e50c8313da"
SIM = "6618e3291553732114b806fc14cba070e4156a18946953e3db2c1d8660f769c9"
PINS = {
    "mcf10a_egf_polar_metabolites":"7b552feb03075fa3b7272b190ce19b852e6d5f31772c91f85a1556652dd5b27b",
    "egf_glycolysis_prediction":"ad6ab223cab43d3f4ad0354c0da33e7041969358c1014366ec2859158d6cf37e",
    "egf_glycolysis_regulation":"6acf0667cd8e59d86c45450e165993b1719ca322705ca43d8cad52edf538805b",
    "pgam_capacity_sensitivity":"d0bdf4ee59c857b4e79e11c601e05553b376f35710bf6413d20e7e72f0f509b4",
    "dusp6_feedback":"32851ac871c9ad14379d3e1f2ab5cf1f037376194437f4a55fa14468f50d3176",
    "dusp6_feedback_high_translation":"4bb61c50c6bc998308537e6deae1383921bb8ff582e3a12ad4c0427e67b999fd",
    "dusp6_feedback_slow_degradation":"bfe85d105772ff6b85ffdecc509a1cfa7b94975c064ef6f852cf5af7cd9703c3",
    "dusp6_feedback_with_pkm2":"e7e3f1cf1f04f593f1cb62c15ef1c2b8b4a0d4b9ed7c83ede049927b997c9d46"}
LABELS = dict(ATP="ATP",ADP="ADP",AMP="AMP",G6P="glucose-6-phosphate",F6P="fructose-6-phosphate",
              F16BP="Fructose 1,6-bisphosphate",ThreePG="3-phosphoglycerate",
              PEP="phosphoenolpyruvate",Lactate="lactate")
NAMES = list(LABELS)
GROUPS = {"all":NAMES,"pgam_three":["F16BP","ThreePG","PEP"],
          "no_lactate":NAMES[:-1],"no_pep":[k for k in NAMES if k!="PEP"],
          "no_lactate_pep":NAMES[:-2],**{k:[k] for k in NAMES}}
CLOCKS = ("matched","staggered","shared")
OBSERVERS = ("run1","run2","mean_log","mean_loss")
TIMES = {"24":slice(0,1),"48":slice(1,2),"both":slice(0,2)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path,pin):
    if digest(path)!=pin:
        raise ValueError(f"Unverified {path}")
    return json.loads(path.read_bytes())


def observe(values):
    if values.shape!=(2,9) or not np.isfinite(values).all() or np.any(values<=0):
        raise ValueError("Two complete positive sets of technical triplicates required")
    avg = values.reshape(2,3,3).mean(2)
    ratios = np.log2(avg[:,1:]/avg[:,:1])
    return np.vstack((ratios,ratios.mean(0)))


def persist(observed):
    output = np.full_like(observed,np.nan)
    output[:,1] = observed[:,0]
    return output


def losses(forecast,observed):
    error = abs(forecast-observed)
    return np.concatenate((error,error[:2].mean(0,keepdims=True)))


def metric(errors,group,hour):
    block = errors[TIMES[hour]][:,[NAMES.index(k) for k in GROUPS[group]]]
    return float(block.mean()) if np.isfinite(block).all() else None


def relative(rows,clock):
    """Jointly changing exposure and harvest differs from changing the mock only."""
    first = rows["staggered"][-1] if clock=="staggered" else rows["treated"][-2]
    base = rows["vehicle"][-2 if clock=="matched" else -1]
    return np.log2(np.stack((first/base,rows["treated"][-1]/rows["vehicle"][-1])))


def analytic(pre,clock,transport=False):
    hours = np.array([24.,48.])
    reference = pre+hours
    exposure = pre+np.expm1(.017*hours)/.017
    if clock in ("shared","staggered"):
        reference[0] += 24
    if clock=="staggered":
        exposure[0] += 24
    if transport:
        p = core.nominal_parameters()
        vmax = p["MCT_Vmax"]*p["MCT_Conc"]
        j = 7.4/5250
        if p["MCT_Keq"]!=1. or j>=vmax:
            raise ValueError("MCT equilibrium or capacity mismatch")
        def cell(duration):
            external = 60*duration*j*(175000*5.25e-9)
            return (j*p["MCT_Km_Lactate"]+(vmax+j)*external)/(vmax-j)
        exposure,reference = cell(exposure),cell(reference)
    out = np.zeros((2,9))
    out[:,NAMES.index("Lactate")] = np.log2(exposure/reference)
    return out


def with_pairs(complete):
    eligible = sorted(set(complete)-{"finite"})
    out = dict(complete)
    for a,b in combinations(eligible,2):
        out[a+"+"+b] = (complete[a]+complete[b])/2
    return out


def best(values):
    minimum = min(values.values())
    return minimum, sorted(k for k,v in values.items() if abs(v-minimum)<=1e-12)


def feedback(cases,pos):
    # The historical 3.12 nM arm is signaling-only and outside this contrast.
    arms = [c for c in cases if c["dose_nM"] in (0.,1.56)]
    if sorted(c["dose_nM"] for c in arms)!=[0.,1.56]:
        raise ValueError("Expected one vehicle and one 1.56 nM response")
    stocks = {c["dose_nM"]:np.asarray(c["metabolic_states"])[:,pos] for c in arms}
    return np.log2(stocks[1.56]/stocks[0.])


def historic():
    sources = {k:read(ROOT/"results"/(k+".json"),p) for k,p in PINS.items()}
    assay = sources["mcf10a_egf_polar_metabolites"]
    expected = [f"{condition}_{i}" for condition in ("DMSO","EGF_24h","EGF_48h") for i in (1,2,3)]
    if assay["within_run_order"]!=expected or assay["ratio_order_hours"]!=[24,48]:
        raise ValueError("Unexpected time order")
    columns = []
    for name in LABELS.values():
        entry = assay["metabolites"][name]
        series = observe(np.asarray(entry["values"]))
        np.testing.assert_allclose(np.exp2(series[2]),entry["geometric_means"],rtol=1e-8)
        columns.append(series)
    observed = np.stack(columns,axis=2)
    unfit = {"flat":np.zeros((2,9))}
    privileged = {}
    restricted = {}
    native = sources["egf_glycolysis_prediction"]
    if native["time_hours"]!=[24,48] or not native["passed"]:
        raise ValueError("Unexpected native time order or quality")
    unfit["original"] = np.asarray([native["forecast"][k]["tight_log2_EGF_over_vehicle"]
                                     for k in NAMES]).T
    for name,run in sources.items():
        if not name.startswith("dusp6_feedback"):
            continue
        if run["metabolic_times_minutes"]!=[1440,2880]:
            raise ValueError("Feedback clock mismatch")
        pos = [run["metabolic_state_names"].index(k) for k in NAMES]
        target = privileged if name.endswith("_with_pkm2") else unfit
        target[name] = feedback(run["cases"],pos)
    for name,entry in sources["egf_glycolysis_regulation"]["models"].items():
        if not entry["passed"]:
            raise ValueError("Unverified calibrated model")
        privileged[name] = np.asarray([entry["forecasts_log2"][k] for k in NAMES]).T
    prior = sources["pgam_capacity_sensitivity"]
    if not prior["passed"] or prior["minutes"][-2:]!=[1440,2880]:
        raise ValueError("PGAM status or clock")
    for factor in ("1.25","2.0","4.0"):
        pred = np.full((2,9),np.nan)
        pos = [NAMES.index(k) for k in prior["stock_order"]]
        pred[:,pos] = np.log2(prior["folds"][factor]["tight"][-2:])
        restricted["PGAM_"+factor] = pred
    return observed,unfit,privileged,restricted


def models(folder):
    receipt = read(folder/"issued.json",SIM)
    if not receipt["verified_limits"] or digest(folder/"segments.npz") != receipt["files"]["segments.npz"]:
        raise ValueError("Unverified metabolic simulation")
    if digest(ROOT/"src/vhcell/glycolysis_minute_reference_v1.py") != receipt["inputs"][
            "src/vhcell/glycolysis_minute_reference_v1.py"]:
        raise ValueError("Core identity mismatch")
    with np.load(folder/"segments.npz") as packet:
        arrays = dict(packet)
    excluded = [k for k,v in receipt["branches"].items() if not v["resolved"]]
    if excluded != ["sustained"]:
        raise ValueError("Unexpected coverage")
    banks = {t:{} for t in CLOCKS}
    pos = [receipt["states"].index(k) for k in NAMES]
    for name,curve in receipt["branches"].items():
        if name in excluded:
            continue
        arm = curve["tight"]
        rows = {k:arrays[arm[k]+"_states"][:,pos] for k in ("vehicle","treated","staggered")}
        for t in CLOCKS:
            banks[t][name] = relative(rows,t)
        for t,j,key in (("matched",0,"matched24"),("matched",1,"matched48"),
                        ("staggered",0,"staggered24")):
            np.testing.assert_allclose(banks[t][name][j],
                [arm["contrasts"][key]["log2"][k] for k in NAMES],rtol=0.,atol=1e-13)
    for t,bank in banks.items():
        for pre in (12,18,24):
            bank[f"biomass_{pre}"] = analytic(pre,t)
        bank["transport"] = analytic(18,t,True)
        bank["lactate_readout"] = np.zeros((2,9))
        bank["lactate_readout"][:,-1] = bank["finite"][:,-1]
    return banks,excluded


def write_csv(dest,columns,rows):
    with (dest/columns[0]).open("x") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(columns[1:])
        writer.writerows(rows)


def score(folder,dest):
    if digest(ROOT/"docs/repeat_systems_metabolite_context_test_plan.md")!=PLAN:
        raise ValueError("Plan mismatch")
    banks,excluded = models(folder)
    observed,base,privileged,partial = historic()
    dest.mkdir()
    details,ranked,aliases = [],[],[]
    # Save the complete direct and paired score field in one streamed table.
    with gzip.GzipFile(filename=dest/"scores.csv.gz",mode="xb",mtime=0) as table:
        table.write(b"clock,observer,hours,group,field,method,mae,improvement_of_finite\n")
        for clock,bank in banks.items():
            direct = {**base,**bank}
            for a,b in combinations(direct,2):
                distance = float(abs(direct[a]-direct[b]).max())
                if distance<=1e-9:
                    aliases.append([clock,a,b,distance])
            field = with_pairs(direct)
            field.update(partial)
            field.update(privileged)
            field["persistence"] = persist(observed)
            kinds = {k:("partial" if k in partial else "privileged" if k in privileged
                        or k=="persistence" else "pair" if "+" in k else "direct") for k in field}
            errs = {k:losses(v,observed) for k,v in field.items()}
            for name,pred in field.items():
                if kinds[name]=="pair":
                    continue
                predictions = np.broadcast_to(pred,observed.shape)
                for i,label in enumerate(OBSERVERS[:3]):
                    for j,hour in enumerate((24,48)):
                        for q,stock in enumerate(NAMES):
                            ref = predictions[i,j,q]
                            if np.isfinite(ref):
                                details.append([clock,label,hour,stock,kinds[name],name,observed[i,j,q],
                                                ref,errs[name][i,j,q]])
            for i,label in enumerate(OBSERVERS):
                for hour in TIMES:
                    for group in GROUPS:
                        values = {k:metric(e[i],group,hour) for k,e in errs.items()}
                        candidate = values["finite"]
                        prefix = [clock,label,hour,group]
                        for name,value in values.items():
                            if value is not None:
                                line = [*prefix,kinds[name],name,value,value-candidate]
                                table.write((",".join(map(str,line))+"\n").encode())
                        for menu,types in (("individual",("direct","partial")),
                                           ("expanded",("direct","partial","pair"))):
                            choices = {k:v for k,v in values.items() if v is not None and
                                       k!="finite" and kinds[k] in types}
                            optimum,ties = best(choices)
                            ranked.append([*prefix,menu,len(choices),candidate,optimum,
                                           optimum-candidate,"|".join(ties)])
    write_csv(dest,["points.csv","clock","observer","hour","stock","field","method","observed",
                    "predicted","absolute_error"],details)
    write_csv(dest,["best.csv","clock","observer","hours","group","menu","rivals","finite",
                    "best","improvement_of_finite","tied_names"],ranked)
    write_csv(dest,["aliases.csv","clock","first","second","max_abs"],aliases)
    report = dict(study=647,plan=PLAN,forecast=SIM,inputs=PINS,excluded=excluded,
                  direct=list(direct),partial=list(partial),privileged=[*privileged,"persistence"],
                  direct_pairs=sum(v=="pair" for v in kinds.values()),points=len(details),
                  comparisons=len(ranked),code=digest(Path(__file__)),
                  files={k:digest(dest/k) for k in ("scores.csv.gz","points.csv","best.csv","aliases.csv")})
    with (dest/"assessment.json").open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    print("Assessment",digest(dest/"assessment.json"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("dest",type=Path)
    score(**vars(parser.parse_args()))
