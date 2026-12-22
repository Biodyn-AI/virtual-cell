"""Six-marker categorical forecasts, using five visible channels and paired samples."""
import numpy as np
from scipy.special import betainc, gammainc, gammaincinv
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from scripts.repeat_five_capture import posterior
from scripts.repeat_pattern_target import BITS

ORDER = BITS.sum(1).astype(int)
W = (1.-2.*((BITS@BITS.T)%2))/8.
SOURCES = ('forest_8','meta_two','readout_direct','path_384','cohort_tabicl_tied','cohort_dpt_tied')
BASE = ('uniform','pooled','personal','personal_product','extra_2','extra_8','random_2',
        'random_8','logistic','neighbors','extra_product','gamma','separate','gamma_product')+tuple(
            src+suffix for src in SOURCES for suffix in ('_product','_adjusted'))
MODELS = ('common','separate_orders','without_gamma','without_networks','without_public',
          'conventional_fit','independent','pattern')


def probabilities(p):
    """Bit zero belongs to the first marker, including when expanding a batch."""
    if p.shape[-1]!=6 or not np.isfinite(p).all() or p.min() < -1.e-10 or p.max()>1.+1.e-10:
        raise ValueError('Require six valid marginal probabilities')
    q = np.ones((*p.shape[:-1],1))
    for value in np.moveaxis(p.clip(0.,1.),-1,0):
        right = value[...,None]*q
        q = np.concatenate((q-right,right),axis=-1)
    return q


def gamma_laws(query,rates,mix,cut,nodes=24):
    """Mix the six threshold indicators after conditioning on a common multiplier."""
    states,_,_ = posterior(query.astype(float),rates[:,:5],mix)
    a,idx = np.unique(4.+query.sum(1),return_inverse=True)
    b = 4.+rates[:,:5].sum(1)
    r = rates[:,5:]
    # Integrating each channel's intensity independently gives an analytic control.
    p = 1.-betainc(a[:,None,None],cut+1.,(b[:,None]/(b[:,None]+r))[None])
    separate = np.einsum('nk,nkj->nj',states,probabilities(p)[idx])
    # Restrict the quadrature tensor to 32 count totals at a time.
    law = np.empty((len(a),len(r),64))
    for start in range(0,len(a),32):
        sl = slice(start,start+32)
        values = gammaincinv(a[sl,None],(np.arange(nodes)+.5)/nodes)
        means = values[:,None,:,None]*(r/b[:,None])[None,:,None,:]
        law[sl] = probabilities(gammainc(cut+1.,means)).mean(2)
    return np.einsum('nk,nkj->nj',states,law[idx]),separate


def tilt(ref,cut,pred):
    """Entropy tilt of the reference distribution subject to the supplied mean rank."""
    out = np.zeros_like(pred,dtype=float)
    for j,col in enumerate(ref.T):
        values,freq = np.unique(col,return_counts=True)
        u = (freq.cumsum()-.5*freq)/len(col)-.5
        lo,hi = np.full(len(pred),-64.),np.full(len(pred),64.)
        for _ in range(36):
            mid = (lo+hi)/2
            weights = freq*np.exp(mid[:,None]*u)
            lower = weights@u < (pred[:,j]-.5)*weights.sum(1)
            lo = np.where(lower,mid,lo)
            hi = np.where(lower,hi,mid)
        out[:,j] = weights[:,values>cut[j]].sum(1)/weights.sum(1)
    return out.clip(.0001,.9999)


def align(prior,target):
    """Preserve the pooled interactions while adjusting binary margins sequentially."""
    if np.min(prior)<=0 or not np.isclose(prior.sum(),1.):
        raise ValueError('Require prior with full support')
    prob = np.tile(prior,(len(target),1))
    for _ in range(12):
        for j in range(6):
            bit = BITS[:,j].astype(bool)
            yes = prob@BITS[:,j]
            no = prob@(~bit)
            prob *= np.where(bit,target[:,j,None]/yes[:,None],(1.-target[:,j,None])/no[:,None])
    return prob


def features(x):
    logs = np.log1p(x.astype(float))
    z = (logs-logs[:128].mean(0))/logs[:128].std(0).clip(.15)
    ranks = (rankdata(x,axis=0)-.5)/len(x)
    return np.column_stack((z,(ranks-.5)*np.sqrt(12),logs/2.))


def fit(x,labels,trees=256):
    models = [cls(n_estimators=trees,min_samples_leaf=leaf,max_features=width,
                  n_jobs=1,random_state=426)
              for cls,width in ((ExtraTreesClassifier,1.),(RandomForestClassifier,'sqrt'))
              for leaf in (2,8)]
    if len(np.unique(labels))>1:
        models += [LogisticRegression(C=1.,max_iter=2000),KNeighborsClassifier(n_neighbors=32,n_jobs=1)]
        for model in models:
            model.fit(x,labels)
    else:
        models = []

    def predict(query):
        p = np.zeros((7,len(query),64))
        if not models:
            p[:,:,labels[0]] = 1.
            return p
        for model,row in zip(models,p[:-1],strict=True):
            row[:,model.classes_] = model.predict_proba(query)
        p[-1] = probabilities(p[1]@BITS)
        return p
    return predict


def project(values):
    """Project onto the categorical simplex along the final coordinate."""
    order = -np.sort(-values,axis=-1)
    threshold = ((order.cumsum(-1)-1.)/np.arange(1,65)).max(-1,keepdims=True)
    return np.maximum(0.,values-threshold)


def moment(p,codes):
    if p.shape!=(len(BASE),len(codes),64) or not np.allclose(p.sum(2),1.,atol=1.e-12,rtol=0.):
        raise ValueError('Require aligned complete laws')
    transformed = np.concatenate((p@W,W[codes][None]))
    matrices = []
    for order in range(1,7):
        block = transformed[:,:,ORDER==order].reshape(len(p)+1,-1)
        matrices.append(block@block.T/len(codes))
    return np.array(matrices)


def parameters(grams,exclude):
    """All orders in a group share the same regression. Singles retain their own group."""
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown site')
    g = np.mean([v for k,v in grams.items() if k!=exclude],axis=0)
    if g.shape!=(6,27,27) or not np.isfinite(g).all():
        raise ValueError('Invalid training moments')
    full = np.arange(len(BASE))
    levels = [[0],[1],[2,3,4,5]]
    menus = [(full,[list(range(6))]),(full,[[i] for i in range(6)]),
             (np.r_[:11,14:26],levels),(np.r_[:16,22:26],levels),(full[:22],levels),
             (full[:11],levels),(full,levels)]
    weights = np.zeros((7,6,len(BASE)))
    for i,(columns,blocks) in enumerate(menus):
        for block in blocks:
            a = g[block].sum(0)
            h = a[np.ix_(columns,columns)]+.0001*np.eye(len(columns))
            weights[i][np.ix_(block,columns)] = np.linalg.solve(h,a[columns,-1])
    return weights


def apply(p,weights):
    coefficients = np.zeros((7,p.shape[1],64))
    coefficients[:,:,0] = 1./8.
    coefficients[:,:,1:] = np.einsum('akc,cna->kna',weights[:,ORDER[1:]-1,:].transpose(1,0,2),
                                      (p@W)[:,:,1:])
    fitted = project(coefficients@W.T)
    independent = probabilities(fitted[-1]@BITS)
    return np.concatenate((fitted[:-1],independent[None],fitted[-1:]))
