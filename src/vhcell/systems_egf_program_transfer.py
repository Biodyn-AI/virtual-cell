"""Estimate rank changes from human process membership and independent array profiles."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr
from xgboost import XGBRegressor

from vhcell import systems_egf_covariance as cov

BASE = ('go_direct','go_inherited','go_regulation','go_ridge','array_ridge','array_tree')
STACKS = ('integrated','center','quantiles','boost','linear','no_go','no_array','neither','joint')
NAMES = STACKS+BASE


def platform(ref,train,position):
    """Normal-tissue intensity, disagreement, breadth and cross-platform discrepancies."""
    x = ref['rma']
    ok = np.isfinite(x).all(1)
    if train.dtype!=bool or train.shape!=(len(x),) or not np.any(ok & train):
        raise ValueError('Bad normal reference')
    column, = np.flatnonzero(ref['tissues']=='mammary gland')
    # Represent absent genes separately. Zero after scaling is mean imputation.
    ranks = np.column_stack([cov.rank.positions(t,train) for t in x.T])[ok]
    breast = ranks[:,column]
    typical = np.median(ranks,1)
    cultured = position[ok]
    values = np.log2(1+x[ok])
    contrast = np.column_stack((typical,breast,breast-typical,breast-cultured,typical-cultured,
                                ranks.std(1),ranks.max(1)-ranks.min(1),values[:,column],
                                values.mean(1),values.std(1),ref['probe_count'][ok],ref['standard_count'][ok]))
    spread = []
    for field in ('spread','variability'):
        s = np.log1p(ref[field][ok]/(1.+x[ok]))
        spread.extend([np.median(s,1),s[:,column]])
    z = np.full((len(train),contrast.shape[1]+len(spread)),np.nan)
    z[ok] = np.column_stack((contrast,*spread))
    return cov.standard(np.column_stack((z,ok,position)),train)


def membership(maps,train):
    """Share evidence across related genes. Downweight large processes within each view."""
    views = []
    for matrix in maps:
        x = matrix.astype(np.float64).tocsr()
        counts = np.asarray(abs(x[train]).sum(0)).ravel()
        weighted = x.multiply((1.+counts/15.)**(-.4)).tocsr()
        norm = np.sqrt(.5+np.asarray(weighted.power(2).sum(1)).ravel())
        views.append(weighted.multiply(1./norm[:,None]).tocsr())
    return views


def sparse_ridge(x,observed,test,target,penalty):
    beta,stop,*_ = lsmr(x[observed],target,damp=np.sqrt(penalty),atol=1.e-7,btol=1.e-7,maxiter=180)
    if stop not in (0,1,2,4,5):
        raise ArithmeticError('Unconverged sparse regression')
    return x[test]@beta


def tree(x,observed,test,y):
    reg = XGBRegressor(objective='reg:absoluteerror',n_estimators=140,max_depth=4,
                       learning_rate=.055,subsample=.85,colsample_bytree=.7,min_child_weight=40,
                       tree_method='hist',max_bin=64,n_jobs=1,random_state=869)
    return reg.fit(x[observed],y).predict(x[test])


def estimate(array,maps,train,y):
    if (train.dtype!=bool or y.shape!=(len(train),3) or not np.isnan(y[~train]).all()
            or np.any(abs(y)>1.) or np.any(np.isfinite(y).sum(0)<3) or len(maps)!=3
            or not np.isfinite(array).all()):
        raise ValueError('Invalid visible outcomes')
    views = membership(maps,train)
    views.append(sparse.hstack(views,format='csr')/np.sqrt(3.))
    a,b = np.triu_indices(array.shape[1])
    design = cov.standard(np.column_stack((array,array[:,a]*array[:,b])),train)
    z = np.column_stack((np.ones(len(y)),design/np.sqrt(len(a))))
    out = np.empty((len(BASE),(~train).sum(),3))
    for j in range(3):
        visible = np.isfinite(y[:,j])
        truth = y[visible,j]
        center = np.median(truth)
        scale = max(1.e-4,np.median(abs(truth-center)))
        u = np.arcsinh((truth-center)/(1.5*scale))
        process = [sparse_ridge(v,visible,~train,u,1.5) for v in views]
        intensity = cov.ridge(z,visible,u,3.)[~train]
        out[:-1,:,j] = center+1.5*scale*np.sinh(np.stack([*process,intensity]).clip(-4,4))
        out[-1,:,j] = tree(array,visible,~train,truth)
    return out.clip(-1.,1.)


def combine(p,bio,array,train,y,j,seeds=(869,1869,2869,3869),epochs=16):
    if (p.shape!=(len(train),15+len(BASE),3) or train.dtype!=bool or train.shape!=(len(p),)
            or y.shape!=(train.sum(),) or not np.isfinite(y).all() or (abs(y)>1).any()
            or not all(np.isfinite(v).all() for v in (p,bio,array))):
        raise ValueError('Invalid calibration')
    center = np.median(y)
    scale = max(.0001,np.median(abs(y-center)))
    def fit(go=True,platform=True,mode='own'):
        # Withhold both direct estimates and the raw summaries in each ablation.
        keep = np.r_[np.ones(15,bool),np.full(4,go),np.full(2,platform)]
        bank = p[:,keep]
        static = np.column_stack((bio,array)) if platform else bio
        x = cov.design(bank,static,train,j,mode)
        wide = bank[:,:,j].T[:,:,None]
        linear,_ = cov.rank.programs.pool(wide[:,train],wide[:,~train],y[:,None])
        neural = [center+scale*cov.learn(x,train,(y-center)/scale,seeds,epochs,loss)
                  for loss in (False,True)]
        boost = tree(x,train,~train,y)
        integrated = .4*neural[0]+.2*(neural[1]+boost+linear[:,0])
        return integrated,*neural,boost,linear[:,0]
    return np.stack((*fit(),fit(go=False)[0],fit(platform=False)[0],
                     fit(False,False)[0],fit(mode='joint')[0])).clip(-1.,1.)
