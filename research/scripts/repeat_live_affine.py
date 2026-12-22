"""Motion relative to four nearby nuclei for the historical two-hour split pilot."""
import numpy as np
from scipy.optimize import root
from scipy.spatial.distance import cdist
from scipy.special import expit,logit
from sklearn.ensemble import HistGradientBoostingClassifier

METHODS=tuple('affine_'+tag for tag in ('base','raw','image','translation','rotated',
        'deformation','weak','strong','boost_base','boost_full','joint'))


def local(focal,neighbors):
    """Residuals at four steps, from most recent to oldest. Positions are newest first."""
    position=neighbors[:,:,1:].transpose(0,2,1,3)
    motion=(neighbors[:,:,:-1]-neighbors[:,:,1:]).transpose(0,2,1,3)
    center=position.mean(2)
    drift=motion.mean(2)
    x=position-center[:,:,None]
    v=motion-drift[:,:,None]
    gram=x.swapaxes(-1,-2)@x
    ridge=.25*(1+np.trace(gram,axis1=-2,axis2=-1))
    coef=np.linalg.solve(gram+ridge[...,None,None]*np.eye(2),x.swapaxes(-1,-2)@v)
    predicted=drift+np.einsum('nti,ntij->ntj',focal[:,1:]-center,coef)
    return focal[:,:-1]-focal[:,1:]-predicted


def summaries(v):
    lengths=np.linalg.norm(v,axis=-1)
    net=np.linalg.norm(v.sum(1),axis=1)
    turn=np.sum(v[:,0]*v[:,1],axis=1)/np.prod(np.hypot(lengths[:,:2],.05),axis=1)
    return np.column_stack([np.log1p(4*lengths[:,0]),np.log1p(4*lengths[:,1:].mean(1)),
                            np.log1p(4*net),turn,net/lengths.sum(1).clip(1.e-8)])


def frame(positions):
    """Select peers at the start of the visible window. Never follow them past issue."""
    n=len(positions)
    if positions.shape!=(n,5,2) or not np.isfinite(positions).all():
        raise ValueError('Five finite planar positions per nucleus are required')
    features={k:np.zeros((n,5)) for k in ('raw','image','translation','joint')}
    features['deformation']=np.zeros((n,4))
    if n<5:return np.zeros(n,bool),features
    d=cdist(positions[:,4],positions[:,4])
    np.fill_diagonal(d,np.inf)
    order=d.argsort(1)
    rows=np.arange(n)
    valid=d[rows,order[:,4]]-d[rows,order[:,3]]>1.e-6
    if not valid.any():return valid,features
    peer=positions[order[valid,:4]]
    motion=positions[:,:-1]-positions[:,1:]
    v=motion[valid]
    features['raw'][valid]=summaries(v)
    features['image'][valid]=summaries(v-(motion.sum(0)-v)/(n-1))
    features['translation'][valid]=summaries(v-(peer[:,:,:-1]-peer[:,:,1:]).mean(1))
    features['joint'][valid]=summaries(local(positions[valid],peer))

    # Matched 422 baseline. None of its six edges touches the focal cell.
    left,right=np.triu_indices(4,1)
    edges=.5*np.log(.25**2+np.sum((peer[:,left]-peer[:,right])**2,axis=-1))
    total=edges[:,:,0]-edges[:,:,4]
    last=edges[:,:,0]-edges[:,:,1]
    acceleration=last-(edges[:,:,1]-edges[:,:,4])/3.
    features['deformation'][valid]=np.column_stack([total.mean(1),last.mean(1),
                                                   acceleration.mean(1),total.std(1)])
    return valid,features


def spatial(positions,field,hours,ix):
    n=len(ix)
    if n==0 or len(np.unique(ix))!=n or positions.shape!=(n,5,2) or field.shape!=(n,) or hours.shape!=(n,):
        raise ValueError('Unaligned or repeated historical rows')
    order=np.lexsort((ix,hours,field))
    cut=np.flatnonzero((np.diff(field[order])!=0)|(np.diff(hours[order])!=0))+1
    support=np.zeros(n,bool)
    columns={}
    for ids in np.split(order,cut):
        active,values=frame(positions[ids])
        support[ids]=active
        values['rotated']=np.zeros_like(values['joint'])
        values['rotated'][active]=np.roll(values['joint'][active],1,axis=0)
        for k,matrix in values.items():
            if k not in columns:columns[k]=np.zeros((n,matrix.shape[1]))
            columns[k][ids]=matrix
    return support,columns


def anchor(z,splits):
    pilot,recent,ranked,timing=z.T
    rate=logit(recent.clip(1.e-5,.99999))-logit(pilot.clip(1.e-5,.99999))
    adjusted=expit(logit(((ranked+timing)*.5).clip(1.e-5,.99999))+.5*rate)
    return ranked+(splits/(splits+32.))*(adjusted-ranked)


def balanced(field):
    _,index,count=np.unique(field,return_inverse=True,return_counts=True)
    return (len(field)/len(count))/count[index]


def fit(x,p,y,field,support,ridge=64.):
    """Ridge on an offset logit. Unsupported cases have exactly zero logit adjustment."""
    n=len(y)
    if not (len(field)==n<len(p)==len(x)==len(support)) or ridge<=0:
        raise ValueError('Incomplete training or query block')
    weights=balanced(field)
    use=weights*support[:n]
    center=use@x[:n]/max(use.sum(),1.e-30)
    sd=np.sqrt(use@((x[:n]-center)**2)/max(use.sum(),1.e-30)).clip(1.e-6)
    design=np.clip((x-center)/sd,-4.,4.)
    design[~support]=0.
    train=design[:n]
    offset=logit(p.clip(1.e-5,.99999))

    def equations(coef):
        prob=expit(offset[:n]+train@coef)
        score=train.T@(weights*(prob-y))+ridge*coef
        hessian=train.T@(train*(weights*prob*(1.-prob))[:,None])+ridge*np.eye(len(coef))
        return score,hessian

    def objective(coef):
        odds=offset[:n]+train@coef
        return weights@(np.logaddexp(0.,odds)-odds*y)+.5*ridge*(coef@coef)

    coef=np.zeros(x.shape[1])
    for _ in range(60):
        grad,hess=equations(coef)
        if abs(grad).max()<2.e-8:break
        step=np.linalg.solve(hess,grad)
        size=1.
        old=objective(coef)
        while objective(coef-size*step)>old-.0001*size*(grad@step)+1.e-9:
            size*=.5
            if size<1.e-10:raise ArithmeticError('Newton line search stalled')
        coef-=size*step
    else:raise ArithmeticError('Score equations did not converge')

    # Levenberg-Marquardt uses finite differences from a fresh zero vector.
    check=root(lambda b:equations(b)[0],np.zeros_like(coef),method='lm',options={'xtol':1.e-12})
    delta=np.max(abs(check.x-coef))
    if not check.success or not delta<1.e-7 or np.max(abs(check.fun))>1.e-6:
        raise ArithmeticError('Independent coefficient check failed')
    pred=expit(offset[n:]+np.clip(design[n:]@coef,-np.log(4.),np.log(4.)))
    pred[~support[n:]]=p[n:][~support[n:]]
    return pred,dict(coefficients=coef.tolist(),center=center.tolist(),sd=sd.tolist(),
                     gradient=float(np.max(abs(grad))),discrepancy=float(delta))


def forecasts(x,positions,z,field,ix,y):
    n=len(y)
    if (x.shape!=(len(ix),30) or z.shape!=(len(ix),10) or field.shape!=(len(ix),)
        or not np.isfinite(x).all() or not (0<=z.min()<=z.max()<=1)
        or not np.array_equal(np.unique(x[:n,0]),np.arange(24,36,2))
        or not np.array_equal(np.unique(x[n:,0]),np.arange(36,48,2))
        or not np.isin(y,[0,1]).all() or np.unique(y).size!=2):
        raise ValueError('Require aligned forward inputs and completed early binary labels')
    support,columns=spatial(positions,field,x[:,0],ix)
    p=anchor(z[:,[0,1,4,9]],int(y.sum()))
    estimates={'base':p[n:]}
    stats={}
    for tag in ('raw','image','translation','rotated','deformation','weak','strong','joint'):
        matrix=columns['joint' if tag in ('weak','strong') else tag]
        weight={'weak':16.,'strong':256.}.get(tag,64.)
        estimates[tag],stats[tag]=fit(matrix,p,y,field[:n],support,weight)

    base=np.column_stack([x[:,1:],z,support,p])
    for name in ('boost_base','boost_full'):
        model=HistGradientBoostingClassifier(max_iter=100,learning_rate=.05,max_leaf_nodes=15,
                  min_samples_leaf=20,l2_regularization=4.,early_stopping=False,random_state=544)
        features=base if name=='boost_base' else np.column_stack([base,columns['joint']])
        model.fit(features[:n],y,sample_weight=balanced(field[:n]))
        estimates[name]=model.predict_proba(features[n:])[:,1]
    info=dict(fits=stats,supported_early=int(support[:n].sum()),supported_query=int(support[n:].sum()))
    return np.column_stack([estimates[tag.removeprefix('affine_')] for tag in METHODS]),info
