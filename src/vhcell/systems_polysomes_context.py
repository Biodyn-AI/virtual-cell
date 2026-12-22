"""Learn a response across whole chromosomes using reference arrays and external priors."""
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from vhcell.systems_setpoint import ridge


FAMILIES = ('tf','pathway','metabolism')
MODES = ('integrated','no_estradiol','no_architecture','shuffled','assay_only')
LEGACY = ('joint','assay','assay_support','source','shuffled','ridge_assay','ridge_joint',
          'median','rtm25','rtm50','rtm100','support_median')


def split_axis(chromosome):
    counts = Counter(chromosome)
    if len(counts)<4:
        raise ValueError('Insufficient chromosome labels')
    totals = np.zeros(4,int)
    groups = {}
    for c in sorted(counts,key=lambda k:(-counts[k],k)):
        i = int(totals.argmin())
        groups[c] = i
        totals[i] += counts[c]
    return np.array([groups[c] for c in chromosome])


def network_effects(graph,train,query,residual):
    """Separate sparse fits without building gene-by-gene similarities."""
    if len(train)!=len(residual) or len(graph)!=3:
        raise ValueError('Misaligned network')
    signal = np.mean(residual,axis=1)
    limit = max(1e-5,4.*np.median(np.abs(signal)))
    signal = signal.clip(-limit,limit)
    estimates = []
    for family in graph:
        block = family[train]
        weight = np.full(len(train),1./8.)
        beta,_ = ridge(block,weight,signal*weight)
        estimates.append(family[query]@beta)
    return np.column_stack(estimates)


def smooth_location(x):
    baseline = x[:,:,:2].mean(axis=-1)
    return np.array([np.median(baseline),max(.01,np.std(baseline))])


def stack_matrix(pred,assay,support,location):
    """Predictions have axes gene, rotation, expert. All transformations are row local."""
    n,r = pred.shape[:2]
    base = np.broadcast_to(np.eye(r),(n,r,r))
    level = np.tanh((assay[:,:,:2].mean(-1)-location[0])/location[1])
    return np.concatenate([base,pred,pred*level[:,:,None]*.42,
                           pred*(support[:,None,None]-.5)*.6],axis=2)


def calibrate(z,y):
    """Regularized smooth median regression, with rotation-specific offsets.

    Calibration stays in units of the training signal. Fixed small residuals
    bound the influence of a rare high-amplitude gene.
    """
    r = y.shape[1]
    scale = max(.001,np.median(np.abs(y-np.median(y))))
    mat = z.reshape(-1,z.shape[-1]).copy()
    mat[:,r:] /= scale
    target = y.ravel()/scale
    reg = np.full(mat.shape[1],.0015)
    reg[:r] = 1.e-6
    def objective(b):
        err = mat@b-target
        s = np.sqrt(err*err+.08**2)
        return s.mean()+.5*np.dot(reg,b*b), mat.T@(err/s)/len(s)+reg*b

    fit = minimize(objective,np.zeros(mat.shape[1]),method='L-BFGS-B',jac=True,
                   options=dict(ftol=1.e-11,gtol=1.e-6,maxiter=750,maxls=40))
    if not fit.success:
        raise ArithmeticError(fit.message)
    beta = fit.x.copy()
    beta[:r] *= scale
    return beta


def consensus(pred,y):
    """Standard positive convex stacking control on the same inner folds."""
    x = pred.reshape(-1,pred.shape[-1])
    scale = max(.001,np.median(np.abs(y-np.median(y))))
    def objective(b):
        err = (x@b-y.ravel())/scale
        s = np.sqrt(err*err+.03**2)
        return s.mean(), x.T@(err/s)/(len(s)*scale)

    n = x.shape[1]
    equality = dict(type='eq',fun=lambda b:b.sum()-1.,jac=lambda b:np.ones(n))
    fit = minimize(objective,np.full(n,1./n),method='SLSQP',jac=True,bounds=[(0.,1.)]*n,
                   constraints=equality,options=dict(ftol=1.e-10,maxiter=300))
    if not fit.success or abs(fit.x.sum()-1.)>1.e-7:
        raise ArithmeticError(fit.message)
    return fit.x


def _smooth_terms(x):
    # Signed, saturating hinges permit a curved effect of the baseline gap
    # and its interaction with mean intensity, including at the detection floor.
    intensity = x[:,:2].mean(1)
    gap = x[:,2]
    f = np.tanh(intensity[:,None]-np.arange(-4.,5.))
    g = np.tanh(2.*gap[:,None]-np.arange(-3.,4.))
    return np.column_stack([x,f,g,(f[:,::2,None]*g[:,None,::2]).reshape(len(x),-1)])


def smooth_fit(assay,y):
    x = _smooth_terms(assay)
    loc = np.median(y)
    scale = max(.001,np.median(abs(y-loc)))
    model = Ridge(alpha=24.)
    weights = np.ones_like(y)
    for _ in range(6):
        model.fit(x,y,sample_weight=weights)
        residual = y-model.predict(x)
        weights = 1./np.sqrt(.2**2+(residual/scale)**2)
    return model,residual


def _tree():
    return HistGradientBoostingRegressor(loss='absolute_error',max_iter=40,learning_rate=.1,
        max_leaf_nodes=12,max_bins=64,min_samples_leaf=512,l2_regularization=1.,
        early_stopping=False,random_state=696)


def _ridge():
    return make_pipeline(StandardScaler(),Ridge(alpha=256.))


def _boost(loss):
    return HistGradientBoostingRegressor(loss=loss,max_iter=70,learning_rate=.065,
        max_leaf_nodes=10,max_bins=96,min_samples_leaf=180,l2_regularization=4.,
        early_stopping=False,random_state=706)


def fit_experts(train,x,labels,blocks,graph,mode):
    """Fit on calibration rows only. Return a stateless, single-rotation predictor."""
    if mode not in MODES or len(train)!=len(x) or len(np.unique(train))!=len(train):
        raise ValueError('Bad training layout')
    n,r,p = x.shape
    if p!=6 or any(labels[k].shape!=(n,r) for k in ('total','poly','y')):
        raise ValueError('Bad training shape')
    y = labels['y'].ravel()
    support = blocks['source'][:,:2].sum(1)
    if mode=='assay_only':
        names = []
    else:
        names = ['source','estradiol','architecture']
        if mode.startswith('no_'):
            names.remove(mode[3:])

    def features(indices,obs,rotation):
        original = blocks['source'][indices]
        legacy = dict(assay=obs,source=original,joint=np.column_stack((obs,original)),
                      assay_support=np.column_stack((obs,original[:,:2])),
                      shuffled=np.column_stack((obs,blocks['permuted'][indices])))
        all_inputs = np.column_stack([obs,np.eye(r)[rotation]]+[blocks[k][indices] for k in names])
        return legacy,all_inputs

    rows = np.repeat(train,r)
    obs = x.reshape(n*r,p)
    legacy,inputs = features(rows,obs,np.tile(np.arange(r),n))
    hist = {}
    if mode=='integrated':
        for name,values in legacy.items():
            hist[name] = _tree().fit(values,y)
        for name in ('assay','joint'):
            hist['ridge_'+name] = _ridge().fit(legacy[name],y)
    base = np.median(y)
    group = {c:np.median(y[support[rows]==c]) for c in np.unique(support[rows])}
    gap = np.median(obs[:,2])
    by_rotation = np.median(labels['y'],axis=0)
    curve,residual = smooth_fit(obs,y)
    effects = None
    if mode!='assay_only':
        effects = network_effects(graph,train,np.arange(len(support)),residual.reshape(n,r))
    models = dict(direct_tree=_boost('absolute_error'),mean_tree=_boost('squared_error'),
                  direct_linear=_ridge(),total_tree=_boost('absolute_error'),poly_tree=_boost('absolute_error'),
                  xgb=XGBRegressor(objective='reg:absoluteerror',learning_rate=.07,n_estimators=85,
                      max_depth=4,max_bin=96,subsample=.85,colsample_bytree=.8,min_child_weight=120,
                      tree_method='hist',n_jobs=1,random_state=706),
                  randomized=ExtraTreesRegressor(n_estimators=72,max_features=.4,
                      min_samples_leaf=60,random_state=706,n_jobs=1))
    for name,model in models.items():
        key = name.split('_')[0] if name in ('total_tree','poly_tree') else 'y'
        model.fit(inputs,labels[key].ravel())

    def predict(indices,features_now,rotation):
        if (features_now.shape!=(len(indices),6) or rotation not in range(r)
                or np.intersect1d(train,indices).size):
            raise ValueError('Invalid prediction rows')
        old,current = features(indices,features_now,np.full(len(indices),rotation))
        fit = {name:model.predict(current).astype(float) for name,model in models.items()}
        fit['two_arm'] = fit.pop('poly_tree')-fit.pop('total_tree')
        fit['smooth'] = curve.predict(_smooth_terms(features_now))
        fit['rotation'] = np.full(len(indices),by_rotation[rotation])
        if effects is not None:
            for i,family in enumerate(FAMILIES):
                fit['graph_'+family] = fit['smooth']+effects[indices,i]
        if hist:
            past = {k:m.predict(old[k.removeprefix('ridge_')]) for k,m in hist.items()}
            past['median'] = np.full(len(indices),base)
            for gain in (25,50,100):
                past['rtm'+str(gain)] = base + gain/100.*(features_now[:,2]-gap)
            past['support_median'] = np.array([group.get(c,base) for c in support[indices]])
            fit.update({'696.'+k:past[k] for k in LEGACY})
        return fit
    return predict
