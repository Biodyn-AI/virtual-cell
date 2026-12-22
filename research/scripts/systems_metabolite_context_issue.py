"""Freeze finite-medium simulations without loading any Hillis response values."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from vhcell import glycolysis_minute_reference_v1 as core
from vhcell import systems_metabolite_context as m


ROOT = Path(__file__).resolve().parents[1]
PLAN = "docs/systems_metabolite_context_plan.md"
BASE = "results/glycolysis_minute_reference_v2.json"
BRODSKY = "results/mcf10a_metabolic_multitask.json.gz"
PAUL = "results/paul_pfk_cdk2_activity.json.gz"
PINS = {
    PLAN:"d894b0f29dbaaa9188c40ab419baf3918a4718727c082753d41cb313ab3b346b",
    "src/vhcell/glycolysis_minute_reference_v1.py":
        "a133f2634ddd0eb241efc542b1d20b9879189f399f9273f9499e7a3922652653",
    BASE:"0102876f589b293b98f5681c9d2c8031ca721756d768a2a131763be7496e4a66",
    BRODSKY:"fcf14d42914108973e66610c680d9f4c9206b3a84cbc6cbd891beaa691869091",
    PAUL:"e31802ff7d2547756ebb36d9d1258021b0251ab5e3422b5a8de7f678b8a31f57"}
CODE = ["scripts/systems_metabolite_context_issue.py",
        "src/vhcell/systems_metabolite_context.py",
        "tests/test_systems_metabolite_context.py",
        "tests/test_systems_metabolite_context_issue.py"]
CLOCK = (0.,5.,60.,240.,480.,720.,1440.,2880.)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def guard(dest):
    allowed = {str((ROOT/name).resolve()) for name in (*PINS,*CODE)}
    allowed.update(str((dest/name).resolve()) for name in ("issued.json","segments.npz"))
    def inspect(event,args):
        if event != "open" or not isinstance(args[0],(str,bytes)):
            return
        path = os.path.realpath(os.fsdecode(args[0]))
        if ("/score_only/" in path or
            (path.startswith(("/Volumes/EXTERNAL_USB/",str(ROOT/"results")+"/")) and path not in allowed)):
            raise PermissionError("Unregistered input: "+path)
    return inspect


def cases(glucose,lactate,rest,stimulated):
    main = dict(control=glucose,treated=glucose,pre=1080,growth=.017,phi=m.PHI,
                feed=(.0175,0.),exchange=(True,True))
    native = core.nominal_parameters()["ATPase_Vmax"]*5250.
    fixed = (False,False)
    stress = dict(main,control=rest,treated=stimulated)
    return dict(finite=main,fixed=dict(main,exchange=fixed),
                glucose_only=dict(main,exchange=(True,False)),
                lactate_only=dict(main,exchange=(False,True)),
                equal_density=dict(main,growth=0.),infinite=dict(main,phi=0.),
                native=dict(main,control=native,treated=native),
                lactate_anchor=dict(main,control=lactate,treated=lactate),
                original_feed=dict(main,feed=(.025,.002)),
                early=dict(main,pre=720),late=dict(main,pre=1440),
                sustained=stress,sustained_fixed=dict(stress,exchange=fixed))


def anchors():
    with gzip.open(ROOT/BRODSKY,"rt") as source:
        b = json.load(source)
    if b["units"]["exchange"] != "nmol per million cells per hour, release positive":
        raise ValueError("Unexpected exchange units")
    flux = b["observed_flux"]["control"]
    with gzip.open(ROOT/PAUL,"rt") as source:
        p = json.load(source)["metabolic_and_OPP_assays"]
    atp = p["ATP_rate_pmol_per_minute_per_1000_cells"]["Glycolytic ATP"]
    values = [-flux["glucose"]["mean"],flux["lactate"]["mean"],
              atp["Quiescent"]["mean"],atp["EV"]["mean"]]
    if values != [222.,379.,12.155,45.63]:
        raise ValueError("Unexpected donor measurements")
    return cases(2*values[0]/60.,values[1]/60.,values[2],values[3])


def gap(x,y):
    return float(np.max(abs(x-y)/(1e-8 + 1e-4*np.maximum(abs(x),abs(y)))))


def identity():
    x = m.start(.025,.002)
    params = core.nominal_parameters()
    old = core.rhs_minutes(core.nominal_initial_state(),params)
    derivative = m.environment(params,0.,0.,(False,False))
    np.testing.assert_array_equal(derivative(0.,x)[:27],list(old.values()))
    legacy = json.loads((ROOT/BASE).read_text())["assessment"]["baseline_diagnostics"]
    target = legacy["fine"]["baseline_terminal_max_abs_RHS_M_per_min"]
    check = m.solve(x,params,0.,0.,(False,False),[0.,100.],"tight")
    final = check["states"][-1]
    measured = max(abs(derivative(100.,final)[:27]))
    if abs(measured-target)>1e-9:
        raise ArithmeticError("Historical 100-minute derivative not reproduced")
    return dict(exact_rhs=True,previous=target,replay=measured)


def run(registered):
    # Reuse only trajectories with identical complete inputs, including the initial
    # state, clock, grade, switches and population history.
    cache,arrays,segments = {},{},{}
    def trajectory(initial,load,phi,growth,exchange,clock,grade):
        key = initial.tobytes(),load,phi,growth,exchange,clock,grade
        if key not in cache:
            label = f"s{len(cache):03d}"
            params = dict(core.nominal_parameters(),ATPase_Vmax=m.capacity(load))
            simulation = m.solve(initial,params,phi,growth,exchange,clock,grade)
            for k in ("states","rates","meters","minutes","volume_ratio","exchange"):
                arrays[label+"_"+k] = simulation[k]
            segments[label] = dict(capacity_pmol_min_1000=load,phi=phi,per_hour=growth,
                                   grade=grade,residuals=simulation["residuals"],
                                   steps=simulation["steps"])
            cache[key] = label
        return cache[key]

    def packet(spec,grade,entry):
        stage = "preparation"
        try:
            prep = trajectory(m.start(*spec["feed"]),spec["control"],m.PHI,0.,(True,True),
                              (0.,spec["pre"]),grade)
            entry[stage] = prep
            initial = np.r_[arrays[prep+"_states"][-1],0.,0.,0.]
            for stage in ("vehicle","treated","staggered"):
                vehicle = stage=="vehicle"
                if stage=="staggered":
                    initial = np.r_[arrays[entry["vehicle"]+"_states"][-2],0.,0.,0.]
                entry[stage] = trajectory(initial,spec["control" if vehicle else "treated"],
                    spec["phi"],0. if vehicle else spec["growth"],spec["exchange"],
                    CLOCK[:-1] if stage=="staggered" else CLOCK,grade)
            v,t,u = [arrays[entry[k]+"_states"] for k in ("vehicle","treated","staggered")]
            entry["contrasts"] = dict(matched24=m.contrast(t[-2],v[-2]),
                                      matched48=m.contrast(t[-1],v[-1]),
                                      staggered24=m.contrast(u[-1],v[-1]))
        except (ArithmeticError,ValueError) as exc:
            entry["failure"] = dict(stage=stage,message=str(exc),kind=type(exc).__name__)

    outputs = {}
    for name,spec in registered.items():
        if sys.platform=="darwin":
            while subprocess.check_output(["sysctl","-n","kern.memorystatus_vm_pressure_level"]).strip()!=b"1":
                time.sleep(10)
        pair = outputs[name] = dict(spec=spec, demand_mM_from_fresh_glucose=dict(
            preparation=m.glucose_requirement(spec["control"],0.,spec["pre"]),
            vehicle=m.glucose_requirement(spec["control"],0.,2880),
            treated=m.glucose_requirement(spec["treated"],spec["growth"],2880)))
        for grade in ("standard","tight"):
            pair[grade] = {}
            packet(spec,grade,pair[grade])
        a,b = pair["standard"],pair["tight"]
        if "failure" not in a and "failure" not in b:
            pair["max_scaled_difference"] = max(gap(arrays[a[k]+"_states"],arrays[b[k]+"_states"])
                    for k in ("preparation","vehicle","treated","staggered"))
            pair["max_log2_difference"] = max(
                abs(arm["log2"][k]-b["contrasts"][timing]["log2"][k])
                for timing,arm in a["contrasts"].items() for k in m.STOCKS)
            pair["resolved"] = pair["max_scaled_difference"]<=1.
        else:
            pair["resolved"] = False
        print(name,pair["resolved"],a.get("failure"),b.get("failure"),flush=True)
    if not all(outputs[k]["resolved"] for k in ("fixed","infinite","equal_density")):
        return outputs,segments,arrays,None
    tests = []
    for grade in ("standard","tight"):
        for name in ("fixed","infinite","equal_density"):
            p = outputs[name][grade]
            tests.append(gap(arrays[p["treated"]+"_states"],arrays[p["vehicle"]+"_states"]))
        for role in ("vehicle","treated","staggered"):
            tests.append(gap(*(arrays[outputs[k][grade][role]+"_states"] for k in ("fixed","infinite"))))
    return outputs,segments,arrays,max(tests)


def issue(dest):
    code = {k:digest(ROOT/k) for k in (*PINS,*CODE)}
    if any(code[k]!=v for k,v in PINS.items()):
        raise ValueError("Unverified source input")
    baseline = identity()
    print("Reference",baseline,flush=True)
    branches,segments,arrays,limit = run(anchors())
    dest.mkdir()
    with (dest/"segments.npz").open("xb") as stream:
        np.savez_compressed(stream,**arrays)
    with np.load(dest/"segments.npz") as packet:
        for k,v in arrays.items():
            np.testing.assert_array_equal(packet[k],v)
    if any(digest(ROOT/k)!=v for k,v in code.items()):
        raise ValueError("Changed source file")
    report = dict(study=643,nominee="finite",inputs=code,identity=baseline,
                  verified_limits=limit is not None and limit<=1.,max_scaled_limit_gap=limit,
                  states=m.STATES,rates=core.RATE_NAMES,meters=m.METERS,
                  branches=branches,segments=segments,files={"segments.npz":digest(dest/"segments.npz")})
    with (dest/"issued.json").open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    print("Issued",digest(dest/"issued.json"),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    request = parser.parse_args()
    sys.addaudithook(guard(request.dest))
    issue(request.dest)
