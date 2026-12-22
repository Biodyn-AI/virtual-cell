"""Use a measured five-carbon profile to update a prior on labeled citrate."""
import numpy as np

from scripts.repeat_citrate_condensation import _check_features, normalized
from scripts.repeat_citrate_within import CALIBRATION, relative_total


def read_glutamate(raw, scale):
    missing = np.eye(6)[0],False
    if len(raw)!=6 or scale not in (1.,100.):
        raise ValueError('Require a full six-component fraction or percentage profile')
    if not all(isinstance(v,(int,float,np.number)) for v in raw):
        return missing
    values = np.asarray(raw,float)/scale
    if not np.isfinite(values).all() or values.min()<-.01 or abs(values.sum()-1.)>.05:
        return missing
    clipped = values.clip(min=0.)
    return (clipped/clipped.sum(),True) if clipped[1:].sum()>0 else missing


def joint(x):
    """Keep the original prior's two precursor counts separate before convolution."""
    _check_features(x)
    pseudo = 2.*CALIBRATION['median_labeled_malate']
    shape = normalized(x[:,5:9]+pseudo*np.asarray(CALIBRATION['malate_shape']))
    zero = x[:,9]
    reference = np.power(zero,CALIBRATION['oxaloacetate_share'])
    oaa_zero = .75*reference+.25*np.maximum(zero,x[:,4])
    acetyl_zero = np.divide(zero,oaa_zero,out=np.zeros_like(zero),where=oaa_zero>0.)
    single = 2.*(x[:,1]+x[:,2])/3.
    double = x[:,3]+x[:,2]/3.
    fraction = np.divide(single,single+double,out=np.zeros_like(zero),where=single+double>0.)
    acetyl = np.column_stack([acetyl_zero,(1.-acetyl_zero)*fraction,(1.-acetyl_zero)*(1.-fraction)])
    oaa = np.column_stack([oaa_zero,shape*(1.-oaa_zero[:,None])])
    return oaa[:,:,None]*acetyl[:,None,:]


def carbon_map(prior, positions=4):
    """Return P(citrate count, surviving count | labeled citrate) per specimen."""
    if (prior.shape!=(len(prior),5,3) or positions not in (4,6) or np.any(prior<0.)
            or not np.isfinite(prior).all() or np.any(prior[:,0,0]>=1.)
            or not np.allclose(prior.sum((1,2)),1.,atol=1.e-12,rtol=0.)):
        raise ValueError('Require a normalized prior with some labeled mass and 4 or 6 possible sites')
    table = np.zeros((len(prior),6,6))
    for i in range(5):
        for a in range(3):
            k = i+a
            if k==0:
                continue
            lost = i/4. if positions==4 else k/6.
            table[:,k-1,k-1] += prior[:,i,a]*lost
            if k<6:
                table[:,k-1,k] += prior[:,i,a]*(1.-lost)
    return table/table.sum((1,2),keepdims=True)


def lift(table, glutamate):
    """Reweight positive survivors only. Keep the prior on losing the sole label."""
    if (table.shape!=(len(glutamate),6,6) or glutamate.shape!=(len(table),6)
            or not np.allclose(table.sum((1,2)),1.) or not np.allclose(glutamate.sum(1),1.)
            or table.min()<0. or glutamate.min()<0.):
        raise ValueError('Require aligned survivor tables and measured glutamate fractions')
    positive = table[:,:,1:]
    total = positive.sum(1,keepdims=True)
    # A missing prior column puts all weight on the same number of labels.
    conditional = np.divide(positive,total,out=np.tile(np.eye(6,5),(len(table),1,1)),where=total>0.)
    p = glutamate[:,1:]
    revised = np.einsum('nkq,nq->nk',conditional,normalized(p))
    updated = table[:,:,0]+positive.sum((1,2))[:,None]*revised
    return np.where(p.sum(1,keepdims=True)>0.,updated,table.sum(2))


def design(x, role, glutamate):
    """Provide identical expanded features to the mechanistic and empirical fits."""
    if (role.shape!=(len(x),) or role.dtype!=np.bool_ or glutamate.shape!=(len(x),6)
            or not np.allclose(glutamate.sum(1),1.,atol=1.e-12,rtol=0.) or glutamate.min()<0.):
        raise ValueError('Require the visible tissue indicator and one measured profile per specimen')
    heavy = glutamate[:,1:]
    mass = heavy.sum(1,keepdims=True)
    shape = np.divide(heavy,mass,out=np.zeros_like(heavy),where=mass>0.)
    return np.column_stack([relative_total(x),role,glutamate,shape,mass/(mass+1.-x[:,9,None]),mass>0.])
