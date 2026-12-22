"""Transfer a source-fitted cell-cycle prior and independent matched-input references."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer

NATIVE = ('intact','clearance_disabled','p53_disabled')
CORE = ('ridge4','spline','extra','neighbor11')


def native_prior(features, states):
    # The original state projector exports replicated DNA at column 3 and free CDK2 at 5.
    rank = (rankdata(states, axis=0)-.5)/len(states)
    coordinates = rank[:,[5,3]]
    prior = []
    for row in features:
        distances = np.sum((coordinates-row[:2])**2, axis=1)
        idx = np.argsort(distances,kind='stable')[:32]
        prior.append(np.average(rank[idx,6],weights=np.exp(-8*(distances[idx]-distances[idx[0]]))))
    return np.asarray(prior)


def convex_weights(inputs, y):
    n = inputs.shape[1]
    center = np.full(n,1/n)
    def objective(w):
        err = inputs@w-y
        return float(np.mean(err**2)+.015*np.sum((w-center)**2))
    def gradient(w):
        return 2*inputs.T@(inputs@w-y)/len(y)+.03*(w-center)
    fit = minimize(objective,center,jac=gradient,method='SLSQP',bounds=[(0.,1.)]*n,
                   constraints=[dict(type='eq',fun=lambda w:w.sum()-1.,jac=lambda w:np.ones_like(w))],
                   options=dict(ftol=1e-12,maxiter=300))
    if not fit.success or np.min(fit.x)<-1e-10 or abs(fit.x.sum()-1)>1e-8:
        raise ValueError(f'Could not estimate source weights: {fit.message}')
    return fit.x


def base_bank(x,y,q,train_priors,query_priors):
    methods = {
        'direct_linear':LinearRegression(),'ridge1':Ridge(1.),'ridge4':Ridge(4.),'ridge12':Ridge(12.),
        'huber':HuberRegressor(max_iter=1000),
        'quadratic':make_pipeline(PolynomialFeatures(2,include_bias=False),Ridge(1.)),
        'spline':make_pipeline(SplineTransformer(n_knots=4,degree=2),Ridge(1.)),
        'extra':ExtraTreesRegressor(n_estimators=128,min_samples_leaf=4,random_state=88,n_jobs=1),
        'forest':RandomForestRegressor(n_estimators=128,min_samples_leaf=4,random_state=88,n_jobs=1),
        'boost':GradientBoostingRegressor(n_estimators=96,learning_rate=.04,max_depth=2,min_samples_leaf=4,random_state=88),
        'boost_huber':GradientBoostingRegressor(loss='huber',n_estimators=96,learning_rate=.04,max_depth=2,min_samples_leaf=4,random_state=88),
        **{f'neighbor{k}':KNeighborsRegressor(k,weights='distance') for k in (3,7,11,21)}
    }
    bank={name:est.fit(x,y).predict(q) for name,est in methods.items()}
    for key,idx in [('phenotype',[1,2]),('prb',[0])]:
        for label,est in [('ridge4',Ridge(4.)),('spline',make_pipeline(SplineTransformer(n_knots=4,degree=2),Ridge(1.))),
                          ('extra',ExtraTreesRegressor(n_estimators=128,min_samples_leaf=4,random_state=88,n_jobs=1))]:
            bank[key+'_'+label]=est.fit(x[:,idx],y).predict(q[:,idx])
    for j,key in enumerate(('prb','dna','area')):
        bank['marker_'+key]=q[:,j];bank['inverse_'+key]=1.-q[:,j]
    bank['constant']=np.full(len(q),np.median(y))
    for mode in NATIVE:
        bank['native_'+mode]=query_priors[mode]
        corrected=Ridge(4.).fit(x,y-train_priors[mode]).predict(q)
        bank['residual_'+mode]=query_priors[mode]+corrected
    return bank


def estimate(x,y,q,curves):
    train={name:native_prior(x,curves[name]) for name in NATIVE}
    query={name:native_prior(q,curves[name]) for name in NATIVE}
    folds=np.arange(len(y))%5
    oof={}
    for fold in range(5):
        val=folds==fold
        preds=base_bank(x[~val],y[~val],x[val],{k:v[~val] for k,v in train.items()},{k:v[val] for k,v in train.items()})
        for name,values in preds.items():
            if name not in oof:oof[name]=np.empty(len(y))
            oof[name][val]=values
    fitted=base_bank(x,y,q,train,query)
    meta={}
    for mode in (*NATIVE,'direct'):
        members=(('residual_'+mode if mode!='direct' else 'forest'),*CORE)
        source=np.column_stack([oof[k] for k in members])
        values=np.column_stack([fitted[k] for k in members])
        w=convex_weights(source,y)
        fitted['convex_'+mode]=values@w
        fitted['equal_'+mode]=values.mean(axis=1)
        meta[mode]=dict(names=list(members),weights=w.tolist())
    direct=[k for k in oof if not k.startswith(('native_','residual_'))]
    best=min(direct,key=lambda k:float(np.mean((oof[k]-y)**2)))
    fitted['source_best_direct']=fitted[best]
    meta['source_best_direct']=best
    return fitted,meta
