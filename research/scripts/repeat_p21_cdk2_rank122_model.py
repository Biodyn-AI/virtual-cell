"""Fit the registered within-acquisition p21 predictors and matched mechanistic ablations."""
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from repeat_p21_adaptive_rank import convex_weights
from repeat_p21_phase_occupancy import intervals, observation as rank_likelihood


def percentile(v):
    return (rankdata(v,axis=0)-.5)/len(v)


def observation(q,states):
    weights=np.full(len(states),1./len(states))
    bounds=intervals(states[:,5],weights)
    target=np.mean(intervals(states[:,6],weights),axis=0)
    values=[]
    for pos in range(0,len(q),64):
        likelihood=rank_likelihood(q[pos:pos+64,None],*bounds)*weights
        values.extend((likelihood@target)/likelihood.sum(axis=1))
    return np.array(values)


def ridge(x,y,q,strength,degree=1):
    model=make_pipeline(PolynomialFeatures(degree,include_bias=False),StandardScaler(),Ridge(strength))
    return model.fit(x,y).predict(q)


def forecasts(features,fold,labels,states,ensemble_only=False):
    x=percentile(features)
    train=np.flatnonzero(fold>=0)
    if len(train)!=len(labels):raise ValueError('Different calibration cells')
    valid=np.isfinite(labels);train=train[valid];raw=labels[valid]
    query=np.flatnonzero(fold<0)
    means={name:observation(x[:,0],curves) for name,curves in states.items()}
    if min(np.bincount(fold[train],minlength=4))<1:raise ValueError('Empty calibration fold')

    def base(rows,values,pred):
        y=percentile(values)
        bank={'inverse_cdk2':1-x[pred,0],'ridge':ridge(x[rows],y,x[pred],4),
              'quadratic':ridge(x[rows],y,x[pred],4,2)}
        for key,prior in means.items():
            bank[key]=np.clip(prior[pred]+ridge(x[rows],y-prior[rows],x[pred],4),0,1)
        return {k:np.clip(v,0,1) for k,v in bank.items()}

    final=base(train,raw,query);oof={k:np.empty(len(train)) for k in final}
    for k in range(4):
        test=fold[train]==k
        b=base(train[~test],raw[~test],train[test])
        for name,value in b.items():oof[name][test]=value
    methods=dict(final);weights={}
    for name,barr,output in [('intact','intact','candidate'),('ablated',None,'matched_ablation'),
                              ('clearance_disabled','clearance_disabled','clearance_stack'),
                              ('p53_disabled','p53_disabled','p53_stack')]:
        panels=['inverse_cdk2','ridge','quadratic']+([barr] if barr else [])
        design=np.column_stack([oof[k] for k in panels])
        w=convex_weights(design,percentile(raw),np.full(len(train),1/len(train)),np.full(len(panels),1/len(panels)),.005)
        methods[output]=np.column_stack([final[k] for k in panels])@w
        weights[name]=dict(zip(['barr' if key==barr else key for key in panels],w.tolist()))
    if ensemble_only:return methods,weights

    y=percentile(raw);q=x[query];t=x[train]
    methods.update(constant=np.full(len(q),.5),cdk2=q[:,0],area=q[:,1],inverse_area=1-q[:,1])
    methods.update({'barr_raw_'+k:v[query] for k,v in means.items()})
    for strength in (.1,1,4,16):
        for degree in (1,2):
            methods[f'ridge{degree}_{strength}']=ridge(t,y,q,strength,degree)
    for direction in (True,False):
        fit=IsotonicRegression(increasing=direction,out_of_bounds='clip').fit(t[:,0],y)
        methods['isotonic_'+str(direction)]=fit.predict(q[:,0])
    for n in (3,7):
        methods['knn_'+str(n)]=KNeighborsRegressor(n_neighbors=n).fit(t,y).predict(q)
    for length in (.15,.4):
        model=KernelRidge(alpha=1,kernel='rbf',gamma=1/(2*length**2))
        methods['kernel_'+str(length)]=y.mean()+model.fit(t,y-y.mean()).predict(q)
    for name,fit in [('extra',ExtraTreesRegressor(n_estimators=128,min_samples_leaf=2,n_jobs=1,random_state=42)),
                     ('forest',RandomForestRegressor(n_estimators=128,min_samples_leaf=2,n_jobs=1,random_state=42)),
                     ('boost',GradientBoostingRegressor(n_estimators=64,max_depth=2,learning_rate=.05,random_state=42))]:
        methods[name]=fit.fit(t,y).predict(q)
    return {k:np.clip(v,0,1) for k,v in methods.items()},weights
