"""Estimate both image occupancy and split probabilities conditional on occupancy."""
import numpy as np
from scipy.optimize import minimize,root
from scipy.special import expit,logit
from scripts.repeat_live_selection import images,menu


CONTROLS=('base','activity','allocation','direct','pooled','rotated','intercept','weak','strong',
          'equal','late','weak_mix','strong_mix','empirical','local','independent','joint')
METHODS=tuple('hurdle_'+k for k in CONTROLS)
ALLOCATIONS=('base','direct','equal','late','weak_mix','strong_mix','joint')
IMAGE_CONTROLS=('base','empirical','local','pooled','equal','rotated','independent','intercept','late','weak','strong')


def components(p):
    """Independent chance of a nonempty image and its conditional cell marginals."""
    with np.errstate(divide='ignore'):
        active=-np.expm1(np.log1p(-p).sum(axis=0))
    conditional=np.divide(p,active,out=np.full(p.shape,1./len(p)),where=active>0)
    return active,conditional


def coherent(q,g):
    if (not np.isfinite(g).all() or not np.isfinite(q).all() or g.max()>1. or g.min()<0.
            or q.min()<0. or np.any(q.max(0)>g+1.e-12) or np.any(q.sum(0)<g-1.e-12)):
        raise ValueError('Cell probabilities inconsistent with image activity')


def activity_fit(x,offset,y,weight,penalty):
    def equations(b):
        p=expit(offset+x@b)
        gradient=x.T@(weight*(p-y))+penalty*b
        curvature=x.T@((weight*p*(1-p))[:,None]*x)+penalty*np.eye(len(b))
        return gradient,curvature
    answer=root(equations,np.zeros(x.shape[1]),method='lm',jac=True,
                options={'ftol':1.e-13,'xtol':1.e-13})
    if np.max(abs(answer.fun))>1.e-8:
        raise ArithmeticError('Unresolved activity fit')
    return answer.x


def mixture(x,y,weight,penalty):
    """Fit the convex mixture, checking stationarity in every feasible direction."""
    eye=np.eye(x.shape[1])
    gram=x.T@(weight[:,None]*x)+penalty*eye
    linear=x.T@(weight*y)+penalty*eye[0]
    scale=max(1.,np.max(abs(gram)))
    def objective(w):
        return (.5*w@gram@w-w@linear)/scale,(gram@w-linear)/scale
    solution=minimize(objective,eye[0],jac=True,method='SLSQP',bounds=[(0.,1.)]*len(eye),
                      constraints={'type':'eq','fun':lambda w:w.sum()-1.,'jac':lambda w:np.ones_like(w)},
                      options={'maxiter':500,'ftol':1.e-14})
    # Solve the equality-constrained equations exactly on the estimated positive face.
    keep=np.flatnonzero(solution.x>1.e-9)
    ones=np.ones((len(keep),1))
    kkt=np.block([[gram[np.ix_(keep,keep)],ones],[ones.T,np.zeros((1,1))]])
    w=np.zeros(len(eye))
    w[keep]=np.linalg.solve(kkt,np.r_[linear[keep],1.])[:-1]
    if w.min()<-1.e-10:
        raise ArithmeticError('Negative probability weight')
    w=np.maximum(w,0.)
    w/=w.sum()
    grad=gram@w-linear
    if grad@w-grad.min()>1.e-8:
        raise ArithmeticError('Unresolved mixture fit')
    return w


def design(z,f,h,records,median=None):
    if (f.shape!=(len(z),) or h.shape!=f.shape or not len(f) or not np.isfinite(f).all()
            or not np.isin(f,records).all()):
        raise ValueError('All recording identities must have early observations')
    p=menu(z)
    rows=images(f,h)
    first=np.array([ids[0] for ids in rows])
    sizes=np.array(list(map(len,rows)))
    if median is None:median=np.median(sizes)
    v=np.empty_like(p)
    a=np.empty(len(rows))
    group=np.empty(len(z),int)
    for i,ids in enumerate(rows):
        if np.any(np.ptp(p[ids,1:3],axis=0)>0):
            raise ValueError('Varying rates in one image')
        active,v[ids]=components(p[ids])
        a[i]=active[0]
        group[ids]=i
    field=np.searchsorted(records,f[first])
    offset=logit(a.clip(1.e-5,.99999))
    rates=logit(p[first,1:3].clip(1.e-5,.99999))
    fixed=np.column_stack([np.ones(len(rows)),offset/2,np.log(sizes/median),rates[:,1]-rates[:,0]]).clip(-2,2)
    x=np.column_stack([fixed,np.eye(len(records))[field]])
    return p,v,a,x,offset,field,h[first],group,rows,median


def fit(z,f,h,y):
    if y.shape!=(len(z),) or not np.isin(y,[0,1]).all() or not np.isin(h,np.arange(24,36,2)).all():
        raise ValueError('Completed training block required')
    records=np.unique(f)
    p,v,a,x,offset,field,time,group,rows,median=design(z,f,h,records)
    if len(rows)!=6*len(records):
        raise ValueError('All six historical images required per recording')
    active=np.bincount(group,y)>0
    empirical=(active.sum()+.5)/(len(active)+1)
    local=(np.bincount(field,active)+6*empirical)/12.
    slopes={}
    mixtures={}
    for clock,half in [('joint',6.),('equal',np.inf),('late',2.)]:
        weights=2.**((time.astype(float)-34)/half)
        weights/=weights.mean()
        slopes[clock]=activity_fit(x,offset,active,weights,2.)
        # Normalize within recordings before dropping inactive images.
        cell_weight=weights[group]
        count=np.bincount(field[group],cell_weight)
        cell_weight*=len(z)/len(records)/count[field[group]]
        occupied=cell_weight*active[group]
        mixtures[clock]=mixture(v,y,occupied,.125)
        if clock=='joint':
            mixtures['direct']=mixture(p,y,cell_weight,.125)
            for tag,penalty in [('weak_mix',.03125),('strong_mix',.5)]:
                mixtures[tag]=mixture(v,y,occupied,penalty)
            for tag,cols,penalty in [('pooled',4,2.),('intercept',1,2.),
                                     ('weak',x.shape[1],.5),('strong',x.shape[1],8.)]:
                slopes[tag]=activity_fit(x[:,:cols],offset,active,weights,penalty)
    return dict(records=records,median=median,empirical=empirical,local=local,slopes=slopes,mixtures=mixtures)


def predict(z,f,h,model):
    """Return forecasts, image probabilities repeated per cell, and seven conditional vectors."""
    if not np.isin(h,np.arange(36,48,2)).all():
        raise ValueError('Require historical assessment clocks')
    p,v,a,x,offset,field,time,group,rows,_=design(z,f,h,model['records'],model['median'])
    slopes=model['slopes']
    g={k:expit(offset+(x[:,:len(b)]*b).sum(1)) for k,b in slopes.items()}
    b=slopes['joint']
    g['rotated']=expit(offset+(x[:,:4]*b[:4]).sum(1)+b[4:][field-1])
    g['empirical']=np.full(len(rows),model['empirical'])
    g['local']=model['local'][field]
    g['base']=g['allocation']=a
    mix=model['mixtures']
    conditionals={k:(v*w).sum(1) for k,w in mix.items() if k!='direct'}
    conditionals['base']=v[:,0]
    direct=(p*mix['direct']).sum(1)
    g['direct']=np.empty(len(rows))
    conditionals['direct']=np.empty(len(z))
    for i,ids in enumerate(rows):
        g['direct'][i],conditionals['direct'][ids]=components(direct[ids])
    g['independent']=g['direct']
    activity=np.column_stack([g.get(k,g['joint'])[group] for k in CONTROLS])
    conditional=np.column_stack([conditionals[k] for k in ALLOCATIONS])
    allocation=[('base' if k=='activity' else k) for k in CONTROLS]
    q=activity*np.column_stack([conditionals.get(k,conditionals['joint']) for k in allocation])
    q[:,0]=p[:,0]
    q[:,3]=direct
    for ids in rows:coherent(q[ids],activity[ids[0]])
    return q,activity,conditional
