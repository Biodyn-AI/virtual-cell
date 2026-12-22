"""Study 855. Contextual rank corrections across adaptation stage and protein."""
import numpy as np
from scipy.special import xlogy
from scripts.repeat_pattern_target import BITS


TIMES=(0,16,64,128,256,384)
DIRECTIONS=tuple(f'regret_{k}_{t}' for k in ('paired','ordinal','binary') for t in TIMES)
CONTROLS=('regret_mean','regret_shared','regret_linear','regret_no_joint',
          'regret_global','regret_local','regret_rotated')
NOMINEE='regret_joint'
METHODS=(*DIRECTIONS,*CONTROLS,NOMINEE)
PAIRS=(('Stanford','Berlin'),('Miami','Melbourne'),('CAVA','Immuno'))


def standard(x):
    return ((x-x.mean())/max(.25,x.std())).clip(-3,3)


def features(x,estimates,state,variance):
    """Return n × six markers × 80 features, centered within a single rank set."""
    n=len(x)
    if (x.shape!=(n,5) or not n or estimates.shape!=(18,n,6) or state.shape!=(n,64)
            or variance.shape!=(n,6) or min(x.min(),state.min())<0
            or not all(np.isfinite(v).all() for v in (x,estimates,state,variance))
            or np.max(abs(state.sum(1)-1.))>1.e-10
            or np.max(abs(estimates.mean(1)-.5))>1.e-10):
        raise ValueError('Invalid visible, rank or state inputs')
    anchor=estimates[3]
    main=np.concatenate([(anchor-.5)[None],np.delete(estimates,3,axis=0)-anchor]).transpose(1,2,0)
    directions=np.stack([anchor-.5,estimates[0]-anchor,estimates[5]-anchor,
                         estimates[9]-anchor,estimates[15]-anchor],axis=2)
    probability=state@BITS
    covariance=(state@np.einsum('ij,ik->ijk',BITS,BITS).reshape(64,-1)).reshape(n,6,6)
    covariance-=probability[:,:,None]*probability[:,None,:]
    total=np.log1p(x.sum(1).astype(float))
    entropy=-xlogy(state,state).sum(1)/np.log(64)
    level=4*(anchor-.5)
    contexts=np.stack(np.broadcast_arrays(level,level**2,standard(total)[:,None],
        standard(np.log1p(x[:,0].astype(float)))[:,None],(x==0).mean(1,keepdims=True),
        total[:,None]/6.,12*variance,probability,entropy[:,None],probability.mean(1,keepdims=True)),2)
    products=(directions[:,:,:,None]*contexts[:,:,None,:]).reshape(n,6,50)
    terms=np.concatenate([main,products,4*covariance,4*covariance*level[:,:,None]],axis=2)
    return terms-terms.mean(0)
