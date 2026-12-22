"""Freeze extracellular lactate predictions using measured uptake and source-only calibration."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.stats import spearmanr
from external_rna_v2 import sha, paired_interval
from exchange_growth_capacity import lactate_yield


def line_name(name, nci_source=False):
    if nci_source:
        name=name.split("_",1)[1]
    cleaned=re.sub("[^A-Z0-9]","",name.upper()).removeprefix("NCI").removesuffix("ATCC")
    # Conservatively treat the H322M variant and its named parent as related.
    return "H322" if cleaned=="H322M" else cleaned


def options(x, y, q, scale):
    """Scale is the units bridge from source to recipient, estimated only from glucose."""
    qold=q/scale
    yield_med=float(np.median(y/x[:,0]))
    # The existing two-point concentration implementation accepts a 1 mol glucose
    # drawdown and computes the direct glycolytic lactate yield capped at two.
    bounded=lactate_yield([1.,0.],[0.,yield_med]) if yield_med>0 else 0.
    yield "bounded_yield", {}, q[:,0]*bounded
    yield "uncapped_yield", {}, q[:,0]*yield_med
    yield "coupling_disabled", {}, np.full(len(q),bounded*np.median(x[:,0])*scale)
    yield "source_target_median", {}, np.full(len(q),np.median(y)*scale)
    yield "two_lactates_per_glucose", {}, q[:,0]*2
    yield "zero_secretion", {}, np.zeros(len(q))
    for cols in ([0],[0,1,2]):
        center=np.median(x[:,cols],axis=0)
        spread=np.maximum(np.std(x[:,cols],axis=0),1e-9)
        xx=(x[:,cols]-center)/spread; qq=(qold[:,cols]-center)/spread
        yc=y-y.mean()
        for penalty in (0.,1.,10.,100.):
            # Center the standardized fit about its mean to leave the intercept unpenalized.
            xx0=xx-xx.mean(0)
            slope=np.linalg.lstsq(xx0.T@xx0+penalty*np.eye(len(cols)),xx0.T@yc,rcond=None)[0]
            pred=(y.mean()+(qq-xx.mean(0))@slope)*scale
            yield "affine_glucose" if len(cols)==1 else "nutrient_ridge", {"penalty":penalty},pred
        if len(cols)>1:
            distances=np.sum((qq[:,None,:]-xx[None,:,:])**2,axis=2)
            for k in (3,7,15):
                idx=np.argsort(distances,axis=1)[:,:min(k,len(y))]
                yield "nutrient_neighbors",{"k":k},np.median(y[idx],axis=1)*scale

    # Glutamine consumption and glutamate return vary between lines. Estimate
    # whether their measured net uptake explains a different glucose-to-lactate
    # partition, using historical yields. Neither metabolite is a lactate proxy.
    glutamine_net=(x[:,1]-x[:,2])/x[:,0]
    query_net=(q[:,1]-q[:,2])/q[:,0]
    centered=glutamine_net-np.median(glutamine_net)
    relative=y/x[:,0]-yield_med
    for penalty in (0.,1.,10.,100.):
        slope=(centered@relative)/(centered@centered+penalty+1e-12)
        ratio=yield_med+slope*(query_net-np.median(glutamine_net))
        yield "nutrient_partition",{"penalty":penalty},q[:,0]*np.clip(ratio,0,2)
        yield "uncapped_nutrient_partition",{"penalty":penalty},q[:,0]*ratio


def forecasts(x,y,q,scale):
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(q).all() and
            (x[:,0]>0).all() and (q[:,0]>0).all() and scale>0):raise ValueError("Invalid uptake panel")
    losses={}
    for i in range(len(x)):
        keep=np.arange(len(x))!=i
        for name,cfg,v in options(x[keep],y[keep],x[i:i+1],1.):
            key=name,json.dumps(cfg);losses[key]=losses.get(key,0.)+float(abs(y[i]-v[0]))/len(x)
    best={}
    for (name,key),value in losses.items():
        if name not in best or value<best[name]["source_loo_mae"]:
            best[name]=dict(setting=json.loads(key),source_loo_mae=value)
    out={name:pred for name,setting,pred in options(x,y,q,scale) if setting==best[name]["setting"]}
    return out,dict(uncapped_yield=float(np.median(y/x[:,0])),source_to_recipient_scale=float(scale),choices=best)


def source(folder):
    import pandas as pd
    sheet=pd.read_excel(folder/"NCI60_curated.xlsx",sheet_name="Table S3",header=1,index_col=0)
    rows=["EX_glc(e)","EX_gln_L(e)","EX_glu_L(e)","EX_lac_L(e)"]
    panel=sheet.loc[rows].T.astype(float)
    ids=[line_name(n,True) for n in panel.index]
    x=panel.iloc[:,:3].to_numpy()*np.array([-1,-1,1]);y=panel.iloc[:,3].to_numpy()
    valid=np.isfinite(x).all(1)&np.isfinite(y)&(x[:,0]>0)
    return np.asarray(ids)[valid],x[valid],y[valid]


def registry(folder):
    with np.load(folder/"inputs.npz") as b:
        return {k:b[k] for k in b.files}


def register(folder,model_file):
    import pandas as pd
    ids,x,y=source(folder)
    # Read only line names and the three permitted donor inputs in the recipient.
    recipient=pd.read_excel(folder/"NSCLC_tableS1.xlsx",usecols=lambda c:c in ["Unnamed: 0","Glc","Gln","Glu"])
    names=recipient.iloc[:,0].tolist();q=recipient[["Glc","Gln","Glu"]].to_numpy(float)
    labels=[line_name(v) for v in names]
    if len(labels)!=len(set(labels)) or len(ids)!=len(set(ids)):raise ValueError("Duplicate normalized cell names")
    reference=pd.read_csv(model_file,usecols=["ModelID","PatientID","CellLineName","StrippedCellLineName","CCLEName"],low_memory=False)
    link={}
    for r in reference.itertuples(index=False):
        patient=r.PatientID if pd.notna(r.PatientID) else r.ModelID
        entries=[r.CellLineName,r.StrippedCellLineName]
        if isinstance(r.CCLEName,str):entries.append(r.CCLEName.split("_",1)[0])
        for alias in entries:
            if isinstance(alias,str) and alias:link.setdefault(line_name(alias),set()).add(patient)
    patients=set().union(*(link.get(t,set()) for t in ids))
    excluded={};kept=[];groups=[]
    for i,t in enumerate(labels):
        if t in ids or link.get(t,set())&patients:excluded[t]="overlapping line or donor";continue
        if not np.isfinite(q[i]).all() or q[i,0]<=0:excluded[t]="missing or nonpositive nutrient input";continue
        memberships=link.get(t,set())
        if len(memberships)>1:excluded[t]="ambiguous patient alias";continue
        groups.append(next(iter(memberships)) if memberships else t);kept.append(i)
    names=np.array(names)[kept];q=q[kept];groups=np.array(groups)
    patient_names=sorted(set(groups),key=lambda g:hashlib.sha256(
        ("flux-pilot-"+min(line_name(v) for v in names[groups==g])).encode()).digest())
    pilot=np.isin(groups,patient_names[:int(0.4*len(patient_names))])
    np.savez_compressed(folder/"inputs.npz",source_ids=ids,x=x,y=y,targets=names,q=q,patient=groups,pilot=pilot)
    (folder/"registration.json").write_text(json.dumps(dict(source=len(x),assayed_lines=len(recipient),eligible=len(names),
        patient_groups=len(patient_names),pilot=int(pilot.sum()),excluded=excluded,
        unresolved_donor=sum(line_name(t)==g for t,g in zip(names,groups)),model_crosswalk_sha256=sha(model_file),
        pilot_subjects=names[pilot].tolist(),held_subjects=names[~pilot].tolist(),
        input_sha256=sha(folder/"inputs.npz"),
        plan_sha256=sha(Path(__file__).resolve().parents[1]/"docs/metabolic_lactate_flux_plan.md"),
        source_sheet_sha256=sha(folder/"NCI60_curated.xlsx"),target_sheet_sha256=sha(folder/"NSCLC_tableS1.xlsx")),indent=2))


def target(folder,names):
    from openpyxl import load_workbook
    registration=json.loads((folder/"registration.json").read_text())
    if sha(folder/"NSCLC_tableS1.xlsx")!=registration["target_sheet_sha256"]:
        raise ValueError("Receiving workbook changed after registration")
    w=load_workbook(folder/"NSCLC_tableS1.xlsx",data_only=True,read_only=True)
    rows=iter(w.active.values);header=next(rows);pos=header.index("Lac");want=set(names)
    # For the local pilot freeze, only named development rows expose an outcome.
    vals={r[0]:r[pos] for r in rows if r[0] in want}
    return np.array([np.nan if vals[t] is None else vals[t] for t in names],float)


def freeze(folder,local):
    r=json.loads((folder/"registration.json").read_text())
    if r["input_sha256"]!=sha(folder/"inputs.npz"):raise ValueError("Inputs changed")
    b=registry(folder)
    x,y,q,subjects=b["x"],b["y"],b["q"],b["targets"]
    if local:
        first=json.loads((folder/"external_seal.json").read_text())
        if first["forecasts_sha256"]!=sha(folder/"external_forecasts.npz"):raise ValueError("External forecasts must be sealed first")
        mask=b["pilot"];x=q[mask];pilot_y=target(folder,subjects[mask])
        use=np.isfinite(pilot_y);y=pilot_y[use];x=x[use];q=q[~mask];subjects=subjects[~mask]
        scale=1.
    else:
        scale=np.median(q[:,0])/np.median(x[:,0])
    pred,cfg=forecasts(x,y,q,scale)
    tag="pilot" if local else "external"
    file=folder/(tag+"_forecasts.npz");np.savez_compressed(file,targets=subjects,**pred)
    (folder/(tag+"_seal.json")).write_text(json.dumps(dict(forecasts_sha256=sha(file),
        script_sha256=sha(Path(__file__)),registration_sha256=sha(folder/"registration.json"),training=len(x),settings=cfg),indent=2))


def score(folder):
    b=registry(folder);out={}
    for tag in ["external","pilot"]:
        file=folder/(tag+"_forecasts.npz");receipt=json.loads((folder/(tag+"_seal.json")).read_text())
        if (sha(file)!=receipt["forecasts_sha256"] or sha(Path(__file__))!=receipt["script_sha256"]
                or sha(folder/"registration.json")!=receipt["registration_sha256"]):
            raise ValueError("Model scoring changed after freeze")
        with np.load(file) as f:
            names=f["targets"];obs=target(folder,names);keep=np.isfinite(obs)
            pos=[b["targets"].tolist().index(n) for n in names[keep]]
            g=b["q"][pos,0];patient=b["patient"][pos]
            primary=abs(obs[keep]-f["bounded_yield"][keep]);rows={}
            if not len(primary):raise ValueError("No held measurement on the registered roster")
            for key in f:
                if key=="targets":continue
                pred=f[key][keep];err=abs(obs[keep]-pred);delta=err-primary
                blocks=sorted(set(patient));diff=[delta[patient==group].mean() for group in blocks]
                rho=float(spearmanr(obs[keep],pred).statistic) if np.ptp(pred)>0 else None
                rows[key]=dict(mae=float(err.mean()),mean_bias=float((pred-obs[keep]).mean()),spearman=rho,
                    yield_mae=float((err/g).mean()),patient_balanced_gain=float(np.mean(diff)),
                    patient_balanced_gain_95=paired_interval(diff),target_error=err.tolist())
            out[tag]=dict(targets=names[keep].tolist(),groups=len(set(patient)),metrics=rows,
                glucose=g.tolist(),observed=obs[keep].tolist(),observed_molar_yield=(obs[keep]/g).tolist(),
                seal_sha256=sha(folder/(tag+"_seal.json")))
    (folder/"scores.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=["register","external","pilot","score"])
    cli.add_argument("folder",type=Path);cli.add_argument("models",nargs="?",type=Path);a=cli.parse_args()
    if a.mode=="register":register(a.folder,a.models)
    elif a.mode=="score":score(a.folder)
    else:freeze(a.folder,a.mode=="pilot")
