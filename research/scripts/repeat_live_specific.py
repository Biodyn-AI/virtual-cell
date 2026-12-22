"""Learn separate changes in division odds for four cell-level predictors."""
import numpy as np
from scipy.special import expit,logit
from scripts import repeat_live_odds as prior
from scripts.repeat_live_switch import memberships

METHODS=tuple('specific_'+k for k in ('half','full','tree','timing','unchanged',
                                       'reversed','common','weak','strong','removed','joint'))


def shifted(z,change):
    pilot,recent=logit(z[:,:2].clip(1.e-5,.99999)).T
    offset=(recent-pilot+change)[:,None]
    cell=logit(z[:,2:].clip(1.e-5,.99999))
    return np.column_stack([expit(cell+.5*offset),expit(cell+offset)])


def inputs(z):
    """First six columns reproduce study 499 exactly, including its adjusted mean."""
    return np.column_stack([prior.inputs(z),shifted(z,0.)])


def augmented(z,groups,y,field,scenarios,reverse=False):
    # Carry the row index through the original duplication procedure to ensure
    # identical scenario weights for the original and the eight new columns.
    mode='reversed' if reverse else 'aligned'
    old,idx,event,record=prior.augmented(z,np.arange(len(y)),y,field,scenarios,mode)
    change=np.log(scenarios)[record%len(scenarios)]
    extra=shifted(z[idx],-change if reverse else change)
    return np.column_stack([old,extra]),groups[idx],event,record


def forecasts(z,birth,hours,field,y):
    n=len(y)
    if (z.shape!=(len(hours),6) or any(v.shape!=hours.shape for v in (birth,field))
            or not (0<=z.min()<=z.max()<=1) or not np.isin(birth,[0,1]).all()
            or y.shape!=(n,) or not np.isin(y,[0,1]).all()
            or not np.array_equal(np.unique(hours[:n]),np.arange(24,36,2))
            or not np.array_equal(np.unique(hours[n:]),np.arange(36,48,2))):
        raise ValueError('Require aligned probabilities and completed early labels only')
    s=z[:,[3,5]].mean(1)
    groups=memberships(birth,s/(s+z[:,0].clip(1.e-5,.99999)))
    strength=y.sum()/(y.sum()+32.)
    center=np.zeros(14)
    center[[1,4]]=[1.-strength,strength]
    raw=inputs(z[n:])
    weights={}
    gaps=[]
    training=augmented(z[:n],groups[:n],y,field[:n],prior.SCENARIOS)

    def fit(mode,extra=range(6,14),penalty=.125,bank=training):
        values,design,label,record=bank
        columns=[*range(6),*extra]
        common=mode=='common'
        if common:
            design=np.ones((len(label),1))
        # The solver normalizes to the duplicated row count. Rescale the prior
        # so its strength relative to the data is unchanged by duplication.
        w,gap=prior.checked_fit(values[:,columns],design,label,record,
                                center[columns],penalty*len(label)/n)
        weights['specific_'+mode]=w.tolist()
        apply=np.ones((len(raw),1)) if common else groups[n:]
        pred=((apply@w)*raw[:,columns]).sum(1)
        replay=sum(apply[:,k]*(raw[:,columns]@row) for k,row in enumerate(w))
        error=float(abs(pred-replay).max())
        if error>1.e-11:
            raise ArithmeticError('Mixture reconstruction failed')
        gaps.extend([gap,error])
        return pred

    nested=fit('nested',[])
    predictions=[fit('half',range(6,10)),fit('full',range(10,14)),
                 fit('tree',[6,7,10,11]),fit('timing',[8,9,12,13])]
    for name,scenarios,reverse in [('unchanged',(1.,),False),('reversed',prior.SCENARIOS,True)]:
        predictions.append(fit(name,bank=augmented(z[:n],groups[:n],y,field[:n],scenarios,reverse)))
    predictions.extend([fit('common'),fit('weak',penalty=.03125),fit('strong',penalty=.5)])
    joint=fit('joint')
    removed=z[n:].copy()
    removed[:,1]=removed[:,0]
    predictions.extend([((groups[n:]@weights['specific_joint'])*inputs(removed)).sum(1),joint])
    return np.column_stack(predictions).clip(0,1),dict(weights=weights,maximum_gap=max(gaps),
                                                       nested=nested.clip(0,1))
