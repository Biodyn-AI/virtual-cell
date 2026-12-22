"""Model the shared and individual components of the earlier optical field response."""
import io
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from repeat_p53_feedback import features, scales


def other_cells(z,field):
    result=np.empty_like(z)
    for f in np.unique(field):
        selected=field==f
        if sum(selected)>1:
            result[selected]=(z[selected].sum(axis=0)-z[selected])/(sum(selected)-1)
        elif (~selected).any():
            result[selected]=z[~selected].mean(axis=0)
        else:
            raise ValueError("No second cell for a shared trajectory")
    return result


def shared_model(z,field,period,ablate):
    spread=scales(z);center=np.median(z,axis=1)
    normalized=(z-center[:,None])/spread[:,None]
    shared=other_cells(normalized,field)
    if ablate:shared=np.broadcast_to(shared[:,-1,None],shared.shape)
    centered=shared-shared.mean(axis=1)[:,None]
    slope=np.maximum(0,(centered*(normalized-normalized.mean(axis=1)[:,None])).sum(axis=1)/((centered**2).sum(axis=1)+.25))
    length=z.shape[1];t=np.arange(length+3);phase=2*np.pi*t/period
    design=np.column_stack([np.ones(len(t)),(t-(length-1))/period,np.cos(phase),np.sin(phase),np.cos(2*phase),np.sin(2*phase)])
    x=design[:length];weights=np.exp(-np.log(2)*(length-1-np.arange(length))/(1.5*period))
    beta=shared@np.linalg.solve(x.T@(x*weights[:,None])+np.diag([0,2,.4,.4,.4,.4]),x.T*weights).T
    predicted=beta@design[-1]
    clipped=np.clip(predicted,shared.min(axis=1)-.5,shared.max(axis=1)+.5)
    previous=length+2-period
    if 0<=previous<=length-1:
        lower=int(np.floor(previous));upper=int(np.ceil(previous))
        seasonal=shared[:,lower]+(previous-lower)*(shared[:,upper]-shared[:,lower])
    else:seasonal=shared.mean(axis=1)
    local=shared[:,-1]+.6*(shared[:,-1]-shared[:,-3])
    attractor=.5*(clipped+seasonal)
    ref=shared[:,-1]
    bank={name:z[:,-1]+spread*slope*(target-ref) for name,target in
          (("common_local",local),("common_season",seasonal),("common_drift_harmonic",clipped),("common_combined",attractor))}
    matched=normalized.mean(axis=1)+slope*(ref-shared.mean(axis=1))
    inputs=np.column_stack([features(z,field),shared[:,-3:],ref-shared[:,-3],ref-shared.mean(axis=1),
                            normalized[:,-1]-matched,slope,local-ref,seasonal-ref,clipped-ref])
    return bank,inputs


def predict(z,field,period):
    outputs={}
    for ablate in (False,True):
        anchor,query=shared_model(z,field,period,ablate)
        tag="flat_" if ablate else ""
        if ablate:outputs["flat_common"]=anchor["common_combined"]
        else:outputs.update(anchor)
        rows=[];targets=[];corrections=[]
        for n in range(6,z.shape[1]-2):
            prefix=z[:,:n];base,f=shared_model(prefix,field,period,ablate)
            rows.append(f)
            targets.append((z[:,n+2]-prefix[:,-1])/scales(prefix))
            corrections.append((z[:,n+2]-base["common_combined"])/scales(prefix))
        x=np.concatenate(rows)
        for label,target,start in (("population_direct",targets,z[:,-1]),("population_correction",corrections,anchor["common_combined"])):
            model=HistGradientBoostingRegressor(loss="absolute_error",max_iter=45,max_leaf_nodes=9,min_samples_leaf=16,random_state=72)
            outputs[tag+label]=start+scales(z)*model.fit(x,np.concatenate(target)).predict(query)
        outputs[tag+"population_blend"]=.5*(outputs[tag+"population_direct"]+outputs[tag+"population_correction"])
    return outputs


if __name__=="__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as x:
        ids=x["ids"];z=x["early"];field=x["field"]
    out={"ids":ids}
    for size in (11,13,15,16,19):
        v=predict(z[:,:size],field,float(sys.argv[1])/40)
        out["names"]=np.array(list(v));out["n"+str(size)]=np.column_stack(list(v.values()))
    tmp=io.BytesIO();np.savez_compressed(tmp,**out);sys.stdout.buffer.write(tmp.getvalue())
