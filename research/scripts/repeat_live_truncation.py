"""Transfer a source-only estimate of hidden age to already issued probabilities."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

NAMES=['unrestricted_age','duration_only','modal_age','rotated_age','age_half','age_twice',
       'joint_age','direct_known','direct_unknown','direct_all','truncated_age']
CAP=np.log(4.)


def duration(hours):
    return np.minimum(np.asarray(hours,dtype=int)//4,7)


def visible(x):
    return np.ascontiguousarray(x[:,[12,13,14,*range(17,30)]],dtype=np.float32)


def restrict(prob,bins):
    eligible=prob*(np.arange(8)>=bins[:,None])
    mass=eligible.sum(1)
    keep=mass>0.
    eligible[keep]/=mass[keep,None]
    eligible[~keep]=prob[~keep]
    return eligible,keep


def rotation(field,hour,active):
    ix=np.flatnonzero(active)
    ix=ix[np.lexsort((hour[ix],field[ix]))]
    boundary=(field[ix][1:]!=field[ix][:-1])|(hour[ix][1:]!=hour[ix][:-1])
    order=np.arange(len(field))
    for group in np.split(ix,np.flatnonzero(boundary)+1):
        order[group]=np.roll(group,1)
    return order


def logit(q):
    p=np.clip(q,1.e-6,1.-1.e-6)
    return np.log(p)-np.log1p(-p)


def adjust(prob,shift):
    odds=np.exp(np.clip(shift,-CAP,CAP))
    return prob*odds/(1.+prob*(odds-1.))


def rate(y):
    return (y.sum()+1.)/(len(y)+2.)


def classifier(x,y,seed):
    return ExtraTreesClassifier(n_estimators=96,max_depth=12,min_samples_leaf=32,
        max_features='sqrt',random_state=seed,n_jobs=1).fit(x,y)


def fit(x,y):
    if (len(x)!=len(y) or np.any(x[:,0]>46) or np.any(x[:,0]%2!=0) or
        np.any(x[:,1]<2) or not np.isin(y,[0,1]).all() or not np.isin(x[:,2],[0,1]).all()):
        raise ValueError('The source must consist of complete two-hour pilot opportunities')
    known=x[:,2]==1
    if not known.any() or known.all():
        raise ValueError('Both birth-history groups required')
    d=duration(x[:,1])
    observed=visible(x)
    counts=np.bincount(d[known],minlength=8)
    events=np.bincount(d[known],weights=y[known],minlength=8)
    q=[rate(y[known]),rate(y[~known]),rate(y)]
    h=(events+128*q[0])/(counts+128)
    age=classifier(observed[known],d[known],37101)
    direct=[classifier(observed[known],y[known],37102),
            classifier(np.column_stack([observed[~known],d[~known]]),y[~known],37103),
            classifier(observed,y,37104)]
    return dict(age=age,direct=direct,rate=np.array(q),counts=counts,events=events,
                hazard=h,prior=counts/counts.sum())


def posterior(forest,x,nclass):
    table=np.zeros((len(x),nclass))
    p=forest.predict_proba(x)
    # Independent aggregation using the saved class counts of reached leaves.
    check=np.zeros_like(p)
    for estimator in forest.estimators_:
        leaves=estimator.apply(x)
        freq=estimator.tree_.value[leaves,0,:]
        check+=freq/freq.sum(1,keepdims=True)
    gap=float(np.max(abs(check/len(forest.estimators_)-p)))
    assert gap<1.e-12
    table[:,forest.classes_.astype(int)]=p
    return table,gap


def predict(model,x,field,base):
    if np.any(x[:,1]<2) or not np.isin(x[:,2],[0,1]).all() or not np.isfinite(base).all():
        raise ValueError('Invalid visible inputs')
    unknown=x[:,2]==0
    d=duration(x[unknown,1])
    v=visible(x)
    raw,err=posterior(model['age'],v,8)
    prob=.95*raw+.05*model['prior']
    current=prob[unknown]
    prior=np.broadcast_to(model['prior'],current.shape)
    h=model['hazard']
    # An observed history limits the latent age from below. No numerical ID or
    # receiving outcome enters the model or any of the truncation conditions.
    masked,keep=restrict(current,d)
    expected,other=restrict(prior,d)
    np.testing.assert_array_equal(other,keep)
    order=rotation(field,x[:,0],unknown)
    rotated,_=restrict(prob[order[unknown]],d)
    center=logit(expected@h)
    global_level=logit(model['prior']@h)
    delta=logit(masked@h)-center
    shifts=[logit(current@h)-global_level,center-global_level,
            logit(h[masked.argmax(1)])-center,logit(rotated@h)-center,
            .5*np.clip(delta,-CAP,CAP),2.*delta,logit(masked@h)-global_level]
    direct=[]
    for j,forest in enumerate(model['direct']):
        a=np.column_stack([v[unknown],d]) if j==1 else v[unknown]
        value,check=posterior(forest,a,2)
        err=max(err,check)
        direct.append(value[:,1])
        q=model['rate'][j]
        shifts.append(logit(.95*value[:,1]+.05*q)-logit(q))
    shifts.append(delta)
    change=np.column_stack(shifts)
    for j in (1,2,3,4,5,6,10):
        change[~keep,j]=0.
    output=np.tile(base[:,None],(1,len(NAMES)))
    output[unknown]=adjust(base[unknown,None],change)
    assert np.isfinite(output).all() and output.min()>=0 and output.max()<=1
    return output,prob,np.column_stack(direct),err
