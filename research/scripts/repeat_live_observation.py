"""Local two-stage probability of a recorded split. Both learners use pilot labels only."""
import numpy as np
from scipy.special import expit,softmax
from scipy.stats import rankdata

NAMES=['observed_direct','observed_joint','observed_open','observed_constant_gate',
       'observed_rotated_gate','observed_fake_gate','observed_fake_both','observed_boundary',
       'observed_rate','observed_flat_split','observed_product']


def images(f,h):
    order=np.lexsort((h,f))
    jumps=(np.diff(f[order])!=0)|(np.diff(h[order])!=0)
    return np.split(order,np.flatnonzero(jumps)+1)


def features(x,f):
    """Use only the eligible cells at the same clock and in the same recording for ranks."""
    if x.shape!=(len(f),30) or not np.isfinite(x).all():
        raise ValueError('Expected the original thirty issue columns')
    z=np.empty((len(x),52))
    z[:,:29]=x[:,1:]
    cols=np.r_[1,11:30]
    for ix in images(f,x[:,0]):
        z[ix,29:49]=(rankdata(x[ix][:,cols],axis=0)-.5)/len(ix)
    speed=z[:,22]
    z[:,-3:-1]=z[:,10:12]/(.25+4.*speed[:,None])
    z[:,-1]=speed/(.25+z[:,23])
    return z


def boundary(z):
    return z[:,[10,11,22,23,24,27,49,50,51]]


def weights(f):
    _,index,n=np.unique(f,return_inverse=True,return_counts=True)
    return (len(f)/len(n))/n[index]


def shuffled(f,h,lag):
    """Hold every witnessed split fixed, and permute the two nonsplit classes."""
    rng=np.random.default_rng(39001)
    fake=lag.copy()
    for ix in images(f,h):
        take=ix[lag[ix]<=0]
        fake[take]=rng.permutation(lag[take])
    return fake


def rotate(v,f,h):
    out=np.empty_like(v)
    for ix in images(f,h):
        out[ix]=np.roll(v[ix],1)
    return out


def learner(x,y,f,query,rounds,*,joint=False):
    """Return probabilities and a numeric tree table for independent traversal."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    classes=np.unique(y)
    if len(classes)==1:
        sole=np.eye(3)[int(classes[0])] if joint else np.array([classes[0]],float)
        return np.tile(sole,(len(query),1)) if joint else np.full(len(query),sole[0]),dict(sole=sole)
    clf=HistGradientBoostingClassifier(loss='log_loss',learning_rate=.075,max_iter=rounds,
        max_leaf_nodes=15,min_samples_leaf=32,l2_regularization=2.,max_bins=127,
        early_stopping=False,random_state=390)
    clf.fit(x,y,sample_weight=weights(f))
    out=clf.predict_proba(query)
    if joint:
        pred=np.zeros((len(query),3))
        pred[:,classes.astype(int)]=out
    else:
        pred=out[:,1]
    # The value at each leaf already includes the learning rate.
    trees=np.zeros((clf.n_iter_,clf.n_trees_per_iteration_,29,6))
    for j,row in enumerate(clf._predictors):
        for k,tree in enumerate(row):
            a=tree.nodes
            assert not a['is_categorical'].any()
            trees[j,k,:len(a)]=np.column_stack([a[col] for col in
                    ('is_leaf','feature_idx','num_threshold','left','right','value')])
    return pred,dict(start=clf._baseline_prediction.ravel(),trees=trees,
                     labels=classes.astype(int),joint=np.array(joint))


def from_nodes(stored,query):
    """Evaluate the exported numerical split conditions without the fitted estimator."""
    if 'sole' in stored:
        return np.tile(stored['sole'],(len(query),1))
    v=np.tile(stored['start'],(len(query),1))
    for row in stored['trees']:
        for k,tree in enumerate(row):
            stack=[(0,np.arange(len(query)))]
            while stack:
                node,ix=stack.pop()
                leaf,col,cut,left,right,value=tree[node]
                if leaf:
                    v[ix,k]+=value
                elif len(ix):
                    go=query[ix,int(col)]<=cut
                    stack.extend([(int(left),ix[go]),(int(right),ix[~go])])
    if not stored['joint']:
        return expit(v)
    p=softmax(v,axis=1) if v.shape[1]>1 else np.column_stack([expit(-v[:,0]),expit(v[:,0])])
    out=np.zeros((len(query),3))
    out[:,stored['labels']]=p
    return out


def forecast(z,f,h,lag,query,qf,qh,*,rounds=160,monitor=None):
    """Separate unconditional, competing-class and conditional fits on identical pilots."""
    raw,models={},{}
    def train(name,target,mask=None,*,spatial=False,joint=False):
        if monitor is not None:
            monitor(name)
        x,test=(boundary(z),boundary(query)) if spatial else (z,query)
        group=f
        if mask is not None:
            x,target,group=x[mask],target[mask],f[mask]
        raw[name],models[name]=learner(x,target,group,test,rounds,joint=joint)
        return raw[name]
    seen=lag>=0
    event=lag>0
    fake=shuffled(f,h,lag)
    g=train('interrupt',~seen)
    q=train('conditional',event,seen)
    direct=train('direct',event)
    joint=train('joint',np.where(seen,event.astype(int),2),joint=True)
    fake_g=train('fake_interrupt',fake<0)
    fake_q=train('fake_conditional',event,fake>=0)
    edge=train('boundary',~seen,spatial=True)
    raw['rates']=np.array([np.average(label,weights=weights(group)) for label,group in
                          [(~seen,f),(event,f),(event[seen],f[seen])]])
    rate,split,conditional=raw['rates']
    p=np.column_stack([direct,joint[:,1],q,(1.-rate)*q,(1.-rotate(g,qf,qh))*q,
                       (1.-fake_g)*q,(1.-fake_g)*fake_q,(1.-edge)*q,
                       np.full(len(q),split),(1.-g)*conditional,(1.-g)*q])
    if not np.isfinite(p).all() or p.min()<0. or p.max()>1.:
        raise ArithmeticError('Invalid split probabilities')
    return p,raw,models
