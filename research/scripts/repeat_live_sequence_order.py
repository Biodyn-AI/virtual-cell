"""Order-sensitive area, shape and motion terms from the last five visible snapshots."""
import numpy as np
from scipy.optimize import root
from scipy.special import expit,logit
from sklearn.ensemble import HistGradientBoostingClassifier
from scripts.repeat_live_selection import menu


METHODS=tuple('sequence_'+t for t in (
    'base','same','order','shape','motion','no_context','raw','weak','strong','reverse',
    'scramble','reassign','boost_base','boost_full','boost_scramble','joint'))


def triples(seq,xy,scale,correct=True):
    """Four forward steps. Stored coordinates run backward from the current image."""
    time=seq[:,::-1].astype(float)
    step=-np.diff(time,axis=1)
    movement=step[:,:,2:].copy()
    if correct and len(seq)>1:
        # The physical unit is shared by the image. Median absorbs float32 reconstruction noise.
        current=xy/np.median(scale)
        for t in range(4):
            start=current-time[:,t,2:]
            dist2=np.subtract.outer(start[:,0],start[:,0])**2
            dist2+=np.subtract.outer(start[:,1],start[:,1])**2
            weight=1./(1.+dist2)
            np.fill_diagonal(weight,0.)
            movement[:,t]-=(weight@step[:,t,2:])/weight.sum(1,keepdims=True)
    m=np.log1p(4*np.linalg.norm(movement,axis=2))
    changes=np.dstack([step[:,:,:2],m])
    return changes/(.05+np.abs(changes).sum(axis=1,keepdims=True))


def products(u):
    """Simultaneous and antisymmetric sums in area/shape, area/motion, shape/motion order."""
    a,b=np.triu_indices(3,1)
    first,second=np.triu_indices(4,1)
    same=(u[:,:,a]*u[:,:,b]).sum(1)
    earlier=u[:,first,:]
    later=u[:,second,:]
    order=(earlier[:,:,a]*later[:,:,b]-earlier[:,:,b]*later[:,:,a]).sum(1)
    return same,order


def features(h,f,ix,seq,xy,scale):
    n=len(h)
    if (not n or f.shape!=(n,) or ix.shape!=(n,) or len(np.unique(ix))!=n or
            not np.isin(h,np.arange(24,48,2)).all() or seq.shape!=(n,5,4) or xy.shape!=(n,2) or
            scale.shape!=(n,) or not np.isfinite(scale).all() or np.any(scale<=0) or
            not np.isfinite(seq).all() or not np.isfinite(xy).all() or np.any(seq[:,0,2:]!=0)):
        raise ValueError('Require visible history ending at a historical issue')
    design={k:np.empty((n,6)) for k in ('joint','scramble','raw','reassign')}
    order=np.lexsort((ix,h,f))
    cut=1+np.flatnonzero((np.diff(f[order])!=0)|(np.diff(h[order])!=0))
    for ids in np.split(order,cut):
        unit=scale[ids]
        if unit.max()>unit.min()*1.000004:
            raise ValueError('Image units disagree')
        u=triples(seq[ids],xy[ids],unit)
        same,ordered=products(u)
        design['joint'][ids]=np.column_stack([same,ordered])
        design['scramble'][ids]=np.column_stack(products(u[:,[0,2,1,3]]))
        design['reassign'][ids]=np.column_stack([same,np.roll(ordered,1,axis=0)])
        raw=triples(seq[ids],xy[ids],unit,correct=False)
        design['raw'][ids]=np.column_stack(products(raw))
    return design


def regression(x,weight,y,offset,penalty):
    n=len(y)
    center=weight@x[:n]/n
    sd=np.sqrt(weight@((x[:n]-center)**2)/n).clip(1.e-6)
    cov=((x-center)/sd).clip(-4.,4.)
    early=cov[:n]
    def gradient(b):
        p=expit(offset[:n]+early@b)
        g=early.T@(weight*(p-y))+penalty*b
        h=early.T@((weight*p*(1-p))[:,None]*early)+penalty*np.eye(len(b))
        return g,h
    model=root(gradient,np.zeros(x.shape[1]),method='lm',jac=True,
               options={'xtol':1.e-13,'ftol':1.e-13})
    if np.max(abs(model.fun))>1.e-7:
        raise ArithmeticError('Unresolved order fit')
    return center,sd,model.x


def predict(z,x,f,y,design):
    n=len(y)
    if (not 0<n<len(x) or len(z)!=len(x) or f.shape!=(len(x),) or not np.isin(y,[0,1]).all()
            or not np.isin(x[:n,0],np.arange(24,36,2)).all()
            or not np.isin(x[n:,0],np.arange(36,48,2)).all()):
        raise ValueError('Expected only completed training observations and historical issues')
    base=menu(z)[:,0]
    offset=logit(base.clip(.00001,.99999))
    context=base/(base+.03)
    _,g,size=np.unique(f[:n],return_inverse=True,return_counts=True)
    weight=(n/len(size))/size[g]
    forecasts={'base':base[n:]}
    stats={}
    trees={}
    restricted={'same':[0,1,2],'order':[3,4,5],'shape':[0,3],'motion':[1,2,4,5]}
    for name in METHODS[1:]:
        k=name.removeprefix('sequence_')
        if k.startswith('boost_'):
            terms=design['scramble' if k=='boost_scramble' else 'joint']
            extra=terms[:,:3] if k=='boost_base' else terms
            predictors=np.column_stack([x[:,1:],z,base,extra])
            tree=HistGradientBoostingClassifier(max_iter=100,learning_rate=.05,
                        max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=4.,
                        early_stopping=False,random_state=584)
            tree.fit(predictors[:n],y,sample_weight=weight)
            trees[k]=tree
            forecasts[k]=tree.predict_proba(predictors[n:])[:,1]
            continue
        if k=='reverse':continue
        terms=design.get(k,design['joint'])
        if k in restricted:terms=terms[:,restricted[k]]
        if k!='no_context':terms=np.column_stack([terms,terms*context[:,None]])
        penalty={'weak':2.,'strong':32.}.get(k,8.)
        center,sd,b=regression(terms,weight,y,offset,penalty)
        stats[k]=dict(mean=center.tolist(),sd=sd.tolist(),slopes=b.tolist())
        def apply(hold):
            change=((hold-center)/sd).clip(-4.,4.)@b
            return expit(offset[n:]+change.clip(-np.log(4.),np.log(4.)))
        forecasts[k]=apply(terms[n:])
        if k=='joint':
            # A refit with every D negated would simply negate the associated coefficients.
            reverse=terms[n:]*np.tile([1.,1.,1.,-1.,-1.,-1.],2)
            forecasts['reverse']=apply(reverse)
    return np.column_stack([forecasts[name[9:]] for name in METHODS]),stats,trees
