"""Numerically recover original NCS pulse equations, including source-code and paper parameter variants."""
import argparse
import ast
import json
from pathlib import Path
import re
import numpy as np
from scipy.integrate import solve_ivp
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

PARAMS="A P C g d_AM T_m T_M T_w T_W d_A d_P d_m d_M d_w d_W k_A k_WA k_MP k_P_m k_P_w R S_max gamma".split()
STATES="ATMs P53 mdm2 MDM2 wip1 WIP1 DSB_i".split()


def read_original(directory):
    catalog=json.loads((directory/"pulses_physical_catalog.json").read_text())
    folder=directory/"phase_reset"/"Deterministic"
    function=folder/"p53sys_DSB.m";driver=folder/"p53soln_DSB_ArnoldTongue.m"
    for path in (function,driver):
        if digest(path)!=catalog["Deterministic/"+path.name]["content_details"]["sha256_hash"]:raise ValueError("Original MATLAB checksum differs")
    text=function.read_text();parameters={}
    for i,name in enumerate(PARAMS,1):
        if not re.search(rf"^{name} = param\({i}\);$",text,re.M):raise ValueError("Parameter ordering changed")
        parameters[name]=float(re.search(rf"^{name} = ([0-9.]+);",driver.read_text(),re.M)[1])
    for i,name in enumerate(STATES,1):
        if not re.search(rf"^{name} = y\({i}\);$",text,re.M):raise ValueError("State ordering changed")
    # Compile only the six named, authenticated scalar rate expressions from the public MATLAB file.
    # The final DNA-break rate switches when NCS is active. Its exact solution independently checks both segments.
    terms=[]
    for i in range(1,7):
        source=re.search(rf"^dydt\({i}\) = (.*);$",text,re.M)[1].replace("^","**")
        expr=ast.parse(source,mode="eval")
        allowed=(ast.Expression,ast.BinOp,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.Pow,ast.Call,ast.Constant,ast.Name,ast.Load)
        for obj in ast.walk(expr):
            if not isinstance(obj,allowed) or isinstance(obj,ast.Name) and obj.id not in set(PARAMS+STATES+["log"]):raise ValueError("Unknown MATLAB term")
            if isinstance(obj,ast.Call) and not (isinstance(obj.func,ast.Name) and obj.func.id=="log"):raise ValueError("Unknown MATLAB function")
        terms.append(compile(expr,"published_NCS_MATLAB","eval"))
    if not all(token in text for token in ("dydt(7) = b_s - r*DSB_i;","dydt(7) = b_b - r*DSB_i;")):raise ValueError("Damage term differs")
    return parameters,terms


def simulate(parameters,terms,amplitude,basal,method):
    from math import log
    fixed={**parameters,"log":log}
    state=np.array([0.,.1947,.1630,.3259,.1253,.0545,2.3])
    grid=np.arange(841)/60
    recorded=[]
    for start,end,birth in ((0,1,amplitude),(1,14,basal)):
        def rhs(time,current):
            context={**fixed,**dict(zip(STATES,current,strict=True))}
            return [*[eval(term,{"__builtins__":{}},context) for term in terms],birth-.315*current[-1]]
        clock=grid[(grid>=start)&(grid<=end)]
        sol=solve_ivp(rhs,(start,end),state,method=method,t_eval=clock,rtol=3e-8,atol=1e-10)
        if not sol.success:raise ValueError(sol.message)
        dsb=birth/.315+(state[-1]-birth/.315)*np.exp(-.315*(clock-start))
        if not np.allclose(dsb,sol.y[-1],rtol=3e-7,atol=2e-6):raise ValueError("Damage state fails its independent analytic solution")
        state=sol.y[:,-1];recorded.extend(sol.y[1,0 if start==0 else 1:])
    return np.array(recorded)


def map_profiles(early,names,profiles):
    means=early.mean(axis=1);centered=early-means[:,None];bank={};loss=[];predictions=[]
    for name,row in zip(names,profiles,strict=True):
        pattern=row[:-1];delta=pattern-pattern.mean();power=delta@delta
        slope=np.maximum(0,(centered@delta)/power) if power else np.zeros(len(early))
        pred=means+slope*(row[-1]-pattern.mean())
        bank["ncs_native_"+name]=np.full(len(early),row[-1])
        bank["ncs_affine_"+name]=pred;predictions.append(pred);loss.append(np.mean((centered-slope[:,None]*delta)**2,axis=1))
    candidates=np.stack(predictions,axis=1)
    bank["ncs_closest_prior"]=candidates[np.arange(len(early)),np.stack(loss,axis=1).argmin(axis=1)]
    return bank


def issue(directory):
    parameters,terms=read_original(directory)
    configs={f"labelled{a}_codebase":(a,.8) for a in (200,300,400,500)}
    configs.update({f"labelled{a}_paperbase":(a,2.3) for a in (200,300,400,500)})
    # The native Arnold-tongue driver transposes its period and amplitude column at assignment.
    configs.update({f"literal{a}":(a/10,.8) for a in range(50,66)})
    names=list(configs);profiles=[];deviations=[]
    for amplitude,basal in configs.values():
        reference=simulate(parameters,terms,amplitude,basal,"LSODA")
        repeated=simulate(parameters,terms,amplitude,basal,"DOP853")
        deviations.append(float(np.max(abs(reference-repeated))))
        if not np.allclose(reference,repeated,rtol=9e-6,atol=2e-6):raise ValueError("The two independent numerical solutions disagree")
        profiles.append(reference)
    profiles=np.stack(profiles)
    curves=directory/"published_ncs_deterministic.npz";save_npz(curves,dict(names=np.array(names),p53=profiles,minutes=np.arange(841)))
    packet=directory/"minnesota_mcf7_20220524_early.npz"
    with np.load(packet,allow_pickle=False) as inp:
        bank=map_profiles(inp["early"],names,profiles[:,np.r_[np.arange(0,721,40),840]]);ids=inp["ids"]
    dest=directory/"minnesota_mcf7_20220524_ode.npz"
    save_npz(dest,dict(ids=ids,names=np.array(list(bank)),values=np.column_stack(list(bank.values()))))
    save_json(dest.with_suffix(".json"),dict(sha256=digest(dest),packet=digest(packet),profiles=digest(curves),methods=len(bank),
      original_catalog=digest(directory/"pulses_physical_catalog.json"),issuer=digest(Path(__file__)),configurations=configs,
      largest_solver_difference=max(deviations),per_profile_difference=deviations))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("directory",type=Path);issue(cli.parse_args().directory)
