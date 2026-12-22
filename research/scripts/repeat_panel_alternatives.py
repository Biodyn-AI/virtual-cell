"""Marker-specific conditional count distributions from one laboratory's references."""
import numpy as np
from numba import njit
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

METHODS=('pooled_qrf_visible','pooled_qrf_full','pooled_xgb_cdf',
         'pooled_xgb_pc','pooled_xgb_resid','pooled_xgb_shrunk')
EDGES=np.unique(np.r_[np.arange(16),np.round(np.geomspace(16,2048,49))]).astype(int)
GRID=EDGES[:-1]
WIDTHS=np.diff(np.log1p(EDGES))

def check_cdf(cdf,n):
    if (cdf.shape!=(n,7,64) or not np.isfinite(cdf).all() or cdf.min()<0
        or cdf.max()>1 or np.any(np.diff(cdf,axis=2)<0)):
        raise ValueError('Require a finite, nondecreasing probability curve at each marker')

def counts(x,n,width):
    if (x.shape!=(n,width) or not np.isfinite(x).all() or x.min()<0 or np.any(x!=np.rint(x))):
        raise ValueError('Expected aligned nonnegative count measurements')

def features(x,query,held,full):
    """Match the visible and reference-excluded features of study 353."""
    counts(x,128,20)
    counts(query,768,20)
    check_cdf(held,128)
    check_cdf(full,768)
    visible=np.log1p(np.vstack((x,query)).astype(float))
    delta=visible-visible.mean(0)
    scale=visible.std(0).clip(.30)
    relative=delta-np.median(delta,axis=1,keepdims=True)
    cdf=np.concatenate([held,full],axis=0).astype(float,copy=False)
    z=np.column_stack([visible,delta/scale,relative/scale,(1-cdf)@WIDTHS,(cdf*(1-cdf))@WIDTHS])
    return z[:128],z[128:]

@njit(cache=False)
def project(values):
    """Width-weighted least squares projection via adjacent violator pooling."""
    result=np.empty_like(values)
    levels=np.empty(64)
    weights=np.empty(64)
    ends=np.empty(64,dtype=np.int64)
    for i in range(len(values)):
        blocks=0
        for j in range(64):
            levels[blocks]=values[i,j]
            weights[blocks]=WIDTHS[j]
            ends[blocks]=j+1
            blocks+=1
            while blocks>1 and levels[blocks-1]<levels[blocks-2]:
                k=blocks-2
                weight=weights[k]+weights[k+1]
                levels[k]=(weights[k]*levels[k]+weights[k+1]*levels[k+1])/weight
                weights[k]=weight
                ends[k]=ends[k+1]
                blocks-=1
        left=0
        for k in range(blocks):
            result[i,left:ends[k]]=min(1.,max(0.,levels[k]))
            left=ends[k]
    return result

@njit(cache=False)
def add_leaf(current,ids,table):
    for i,node in enumerate(ids):
        for j in range(64):
            current[i,j]+=table[node,j]

def quantile_forest(x,y,q,*,seed,trees):
    """Every terminal partition defines weights on all references assigned to that leaf."""
    forest=RandomForestRegressor(n_estimators=trees,n_jobs=1,random_state=seed,
             max_features=1/3,min_samples_leaf=8,bootstrap=True)
    forest.fit(x,np.log1p(y.astype(float)))
    observed=y[:,None]<=GRID
    cdf=np.zeros((len(q),64))
    for tree in forest.estimators_:
        nodes=tree.apply(x)
        order=np.argsort(nodes)
        leaf,starts,size=np.unique(nodes[order],return_index=True,return_counts=True)
        table=np.zeros((tree.tree_.node_count,64))
        table[leaf]=np.add.reduceat(observed[order],starts,axis=0,dtype=np.int64)/size[:,None]
        add_leaf(cdf,tree.apply(q),table)
    return cdf/trees

class Boost:
    """Reuse the histogram binning and the query matrix across marker fits."""
    def __init__(self,x,q):
        self.train=xgb.QuantileDMatrix(x,max_bin=64,nthread=1)
        self.test=xgb.DMatrix(q,nthread=1)
        self.n=len(q)

    def estimate(self,y,seed,rounds,binary=False):
        self.train.set_label(y)
        params=dict(device='cpu',tree_method='hist',max_bin=64,nthread=1,
                    objective='binary:logistic' if binary else 'reg:squarederror',
                    max_depth=4,eta=.08,reg_lambda=6.,colsample_bytree=.8,
                    min_child_weight=8. if binary else 20.,seed=seed)
        fit=xgb.train(params,self.train,num_boost_round=rounds)
        return fit.predict(self.test)

    def binary(self,targets,seed,rounds):
        cdf=np.empty((self.n,64))
        for k,column in enumerate(targets.T):
            if k and np.array_equal(column,targets[:,k-1]):
                cdf[:,k]=cdf[:,k-1]
            elif np.all(column==column[0]):
                cdf[:,k]=float(column[0])
            else:
                cdf[:,k]=self.estimate(column.astype(float),seed,rounds,binary=True)
        return project(cdf)

    def components(self,targets,seed,rounds,parent=None):
        center=targets.mean(0)
        scale=np.sqrt(WIDTHS)
        centered=(targets-center)*scale
        eig,basis=np.linalg.eigh(centered.T@centered/len(targets))
        active=np.flatnonzero(eig>1.e-12)[-8:][::-1]
        decision=np.broadcast_to(center,(self.n,64)).copy()
        if len(active):
            directions=basis[:,active]
            # Make the sign deterministic even when eigenvector conventions differ.
            peak=np.argmax(abs(directions),axis=0)
            directions*=np.sign(directions[peak,np.arange(len(active))])
            scores=centered@directions
            predicted=np.column_stack([self.estimate(z,seed,rounds) for z in scores.T])
            decision+=(predicted@directions.T)/scale
        if parent is not None:
            decision+=parent
        return project(decision)

def predict(x,y,held,q,parent,*,trees=64,binary_rounds=72,rounds=96,progress=None):
    """Fit on 128 measured examples per person. No query outcomes are accepted."""
    check_cdf(held,len(x))
    check_cdf(parent,len(q))
    counts(y,len(x),7)
    if (x.shape[1:]!=(74,) or q.shape[1:]!=(74,) or not np.isfinite(x).all() or not np.isfinite(q).all()):
        raise ValueError('Require finite matching reference and query features')
    shrink=len(x)/(len(x)+12000.)
    bank=np.empty((len(METHODS),len(q),7,64),dtype=np.float32)
    booster=Boost(x,q)
    for j in range(7):
        seed=363+j
        for k,width in enumerate((60,74)):
            bank[k,:,j]=quantile_forest(x[:,:width],y[:,j],q[:,:width],seed=seed,trees=trees)
        observed=(y[:,j,None]<=GRID).astype(float)
        bank[2,:,j]=booster.binary(observed,seed,binary_rounds)
        bank[3,:,j]=booster.components(observed,seed,rounds)
        residual=observed-held[:,j]
        adjusted=booster.components(residual,seed,rounds,parent[:,j])
        bank[4,:,j]=adjusted
        bank[5,:,j]=parent[:,j]+shrink*(adjusted-parent[:,j])
        if progress is not None:
            progress(j)
    for matrix in bank:
        check_cdf(matrix,len(q))
    return bank
