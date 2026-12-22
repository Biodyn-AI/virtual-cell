"""Known-time and matched-history controls for the previously selected p21 production rule."""
import io
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from repeat_p53_feedback import features, scales
from repeat_p21_coupling import turnover, donor_features


def template(p, mode):
    hours=.5*np.arange(p.shape[1])
    if mode=="delayed":
        return p[:,np.maximum(0,np.arange(p.shape[1])-3)]
    driver=hours if mode=="ramp" else .05+np.exp(-.5*((hours-2.5)/1.2)**2)+.55*np.exp(-.5*((hours-7.5)/1.2)**2)
    return np.broadcast_to(driver,p.shape).copy()


def alternate_population(z,field):
    result=np.empty_like(z)
    for level in np.unique(field):
        active=field==level
        if (~active).any():
            result[active]=z[~active].mean(axis=0)
        elif len(z)>1:
            result[active]=(z.sum(axis=0)-z)/(len(z)-1)
        else:
            raise ValueError("No second cell for a leave-one-cell-out reference")
    return result


def clock_design(z,field,donor,measured):
    now=(z.shape[1]-1)*.5
    angles=2*np.pi*now/np.array([4.5,5.5,6.5])
    clocks=np.broadcast_to(np.r_[now,np.log1p(now),np.sin(angles),np.cos(angles)],(len(z),8))
    base=[features(z,field),clocks]
    if measured:base.append(donor_features(donor))
    return np.column_stack(base)


def clocks(z,field,donor):
    controls={}
    for measured in (False,True):
        design=[];target=[]
        for n in range(6,z.shape[1]-2):
            prefix=z[:,:n]
            design.append(clock_design(prefix,field,donor[:,:n],measured))
            target.append((z[:,n+2]-prefix[:,-1])/scales(prefix))
        x=np.concatenate(design);y=np.concatenate(target);q=clock_design(z,field,donor,measured)
        estimators={"ridge":Ridge(10.),"boosting":HistGradientBoostingRegressor(loss="absolute_error",max_iter=45,max_leaf_nodes=9,min_samples_leaf=16,random_state=72)}
        for name,est in estimators.items():
            label=("clock_p53_" if measured else "clock_only_")+name
            controls[label]=z[:,-1]+scales(z)*est.fit(x,y).predict(q)
    for source in ("ramp","canonical","delayed"):
        controls["coupled_driver_"+source]=turnover(z,template(donor,source),.5)
    controls["coupled_crossfield_p21"]=turnover(z,alternate_population(z,field),.5)
    return controls


if __name__=="__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as x:
        ids=x["ids"];outputs=clocks(x["early"],x["field"],x["upstream"])
    tmp=io.BytesIO();np.savez_compressed(tmp,ids=ids,names=np.array(list(outputs)),values=np.column_stack(list(outputs.values())))
    sys.stdout.buffer.write(tmp.getvalue())
