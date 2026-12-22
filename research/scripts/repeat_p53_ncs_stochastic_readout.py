"""Reproduce the original stochastic DSB-only ODE and map published ensembles into fluorescence."""
import argparse
import json
import re
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def derivative(state,breaks):
    atm,p53,mdm_rna,mdm,wip_rna,wip=state.T
    return np.column_stack([30.5*atm**2/((1+atm**2/.5)*(1+wip/.14))-.16*atm-22*atm*wip+.2*np.log1p(breaks/9),
        1.4-.1*p53-2.5*mdm*(p53/(.15+p53))*(1+2/(1+atm)),
        1.2*p53/(1+p53)-mdm_rna,4*mdm_rna-2*mdm-20*atm*mdm,
        1.2*p53/(1+p53)-1.3*wip_rna,wip_rna-2.3*wip])


def native_reference(initial,events,clock):
    """Independent high-precision integration on each interval with one fixed number of DNA breaks."""
    state=initial.copy();out=np.full(len(clock),np.nan);out[0]=state[1]
    for i,(start,count) in enumerate(events[:-1]):
        if start>=clock[-1]:break
        end=min(float(events[i+1,0]),clock[-1])
        if end<=start:continue
        rows=np.flatnonzero((clock>start)&(clock<=end));times=np.unique(np.r_[clock[rows],end])
        sol=solve_ivp(lambda _,y:derivative(y[None,:],np.array([count]))[0],(start,end),state,
              method="LSODA",t_eval=times,rtol=1e-9,atol=1e-11)
        if not sol.success:raise ValueError(sol.message)
        state=sol.y[:,-1];out[rows]=sol.y[1,:len(rows)]
    if not np.isfinite(out).all():raise ValueError("Reference event stream ended early")
    return out


def rk4(initial,events,clock,step):
    state=initial.copy();n=len(events);width=max(map(len,events))
    event_time=np.full((n,width),np.inf);event_count=np.zeros((n,width))
    for j,array in enumerate(events):
        if array[0,0]!=0 or np.any(np.diff(array[:,0])<0) or array[-1,0]<clock[-1]:raise ValueError("Malformed event stream")
        event_time[j,:len(array)]=array[:,0];event_count[j,:len(array)]=array[:,1]
    pointer=np.zeros(n,dtype=int);time=np.zeros(n);ix=np.arange(n);out=np.repeat(state[:,1,None],len(clock),axis=1)
    # Different cells can hit a birth/death event at different times in one iteration. No step crosses its next event.
    for k,target in enumerate(clock[1:],1):
        while np.any(time<target-1e-12):
            while np.any(event_time[ix,pointer+1]<=time+1e-13):
                pointer+=(event_time[ix,pointer+1]<=time+1e-13)
            stop=np.minimum(np.minimum(time+step,target),event_time[ix,pointer+1]);dt=(stop-time)[:,None]
            active=event_count[ix,pointer]
            a=derivative(state,active);b=derivative(state+.5*dt*a,active);c=derivative(state+.5*dt*b,active);d=derivative(state+dt*c,active)
            state+=dt*(a+2*b+2*c+d)/6;time=stop
        out[:,k]=state[:,1]
    return out


def ensemble(early,profiles,label):
    t=np.r_[np.arange(0,721,40),840];p=profiles[:,t]
    curves=np.row_stack([p.mean(axis=0),np.median(p,axis=0),p]);center=early.mean(axis=1)
    centered=early-center[:,None];native=curves[:,:-1];delta=native-native.mean(axis=1,keepdims=True)
    coef=np.maximum(0,(centered@delta.T)/np.maximum((delta**2).sum(axis=1),1e-20))
    pred=center[:,None]+coef*(curves[:,-1]-native.mean(axis=1))[None,:]
    error=np.sum((centered[:,None,:]-coef[:,2:,None]*delta[None,2:,:])**2,axis=2)/early.shape[1]
    prior=np.exp(-5*(error-error.min(axis=1,keepdims=True))/np.maximum(np.mean(centered**2,axis=1,keepdims=True),1e-20))
    return {f"{label}_mean_affine":pred[:,0],f"{label}_median_affine":pred[:,1],
            f"{label}_nearest_sample":pred[np.arange(len(early)),2+error.argmin(axis=1)],
            f"{label}_weighted_samples":(pred[:,2:]*prior).sum(axis=1)/prior.sum(axis=1)}


def issue(root):
    imported=root/"original_ncs_stochastic.npz";cert=json.loads(imported.with_suffix(".json").read_text())
    if cert["raw"]!=digest(imported):raise ValueError("Invalid original stochastic source")
    with np.load(imported,allow_pickle=False) as archive:
        event_data=archive["events"];offsets=archive["offsets"];groups={s:archive[s] for s in ("joint100","joint300")}
    events=[event_data[a:b] for a,b in zip(offsets[:-1],offsets[1:],strict=True)]
    start=np.random.default_rng(74).uniform(0,10,(len(events),6))*np.array([0,.1947,.1630,.3259,.1253,.0545])[None,:]
    time=np.arange(841)/60
    # Check every source parameter and the vectorized derivative against the authenticated MATLAB scalar expressions.
    from repeat_p53_ncs_mechanism import read_original,PARAMS,STATES
    parameters,expressions=read_original(root);model=root/"phase_reset/Stochastic/DSB noise only"
    catalog=json.loads((root/"pulses_physical_catalog.json").read_text())
    for source in (model/"DSBNoiseOnly_p53Soln_ArnoldTongue.m",model/"p53sys_DSBin.m"):
        if digest(source)!=catalog[str(source.relative_to(root/"phase_reset"))]["content_details"]["sha256_hash"]:raise ValueError("Original noise-only MATLAB code differs")
    matlab=(model/"DSBNoiseOnly_p53Soln_ArnoldTongue.m").read_text()
    params={k:float(re.search(rf"^{k} = ([0-9.]+);",matlab,re.M)[1]) for k in PARAMS}
    if {n for n in params if params[n]!=parameters[n]}!={"S_max"} or params["S_max"]!=.2:raise ValueError("Published noise-only parameter set changed")
    noise_rates=(model/"p53sys_DSBin.m").read_text()
    fixed=(root/"phase_reset/Deterministic/p53sys_DSB.m").read_text()
    def rate_terms(body):
        return [re.search(rf"^dydt\({i}\) = (.*);$",body,re.M)[1].replace(" ","").replace("(DSB_i/gamma)","DSB_i/gamma") for i in range(1,7)]
    if rate_terms(noise_rates)!=rate_terms(fixed):raise ValueError("Two native MATLAB rate sets diverged")
    counts=np.arange(len(start),dtype=float)
    check=derivative(start,counts)
    for i,(state,count) in enumerate(zip(start,counts,strict=True)):
        context={**params,**dict(zip(STATES,[*state,count],strict=True)),"log":np.log}
        original=[eval(term,{"__builtins__":{}},context) for term in expressions]
        if not np.allclose(check[i],original,atol=1e-12):raise ValueError("Published scalar MATLAB derivative differs")
    coarse=rk4(start,events,time,1/180);fine=rk4(start,events,time,1/360)
    delta=float(np.max(abs(coarse-fine)))
    exact=[float(np.max(abs(fine[i]-native_reference(start[i],events[i],time)))) for i in range(3)]
    if delta>3e-4 or max(exact)>3e-5:raise ValueError(f"Stochastic ODE numerical uncertainty {delta}, {exact}")
    groups["dsb_only"]=fine
    # Analytic expectation for the immigration/death process starts with the published initial count distribution.
    count=np.stack([a[np.searchsorted(a[:,0],time,side="right")-1,1] for a in events])
    mean=count[:,0].mean();after=200/.315+(mean-200/.315)*np.exp(-.315)
    expected=np.where(time<=1,200/.315+(mean-200/.315)*np.exp(-.315*time),.8/.315+(after-.8/.315)*np.exp(-.315*(time-1)))
    sem=count.std(axis=0,ddof=1)/np.sqrt(len(events));z=np.divide(abs(count.mean(axis=0)-expected),np.maximum(sem,.1))
    if z.max()>5.5 or np.any(count<0):raise ValueError("Original event stream failed its population mean or nonnegativity test")
    reference=root/"original_ncs_dsb_traces.npz";save_npz(reference,dict(p53=fine,initial=start,minutes=np.arange(841)))
    save_json(reference.with_suffix(".json"),dict(sha256=digest(reference),code=digest(Path(__file__)),step_halving_max=delta,
        independent_lsoda_max=exact,analytic_DSB_mean_max_se=float(z.max()),repaired_processes=len(events)))
    packet=root/"minnesota_mcf7_20220524_early.npz"
    with np.load(packet,allow_pickle=False) as early:
        x=early["early"];ids=early["ids"];cols={};stability={}
        for name,profiles in groups.items():
            full=ensemble(x,profiles,name);half=ensemble(x,profiles[:64],name);cols.update(full)
            stability[name]={k:float(np.mean(abs(full[k]-half[k]))) for k in full}
    out=root/"minnesota_mcf7_20220524_stochastic.npz";save_npz(out,dict(ids=ids,names=np.array(list(cols)),values=np.column_stack(list(cols.values()))))
    save_json(out.with_suffix(".json"),dict(sha256=digest(out),packet=digest(packet),raw=digest(imported),simulator=digest(reference),methods=len(cols),
        early_only_change_from_64_to_128=stability))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("root",type=Path);issue(cli.parse_args().root)
