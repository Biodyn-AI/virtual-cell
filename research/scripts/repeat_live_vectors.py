"""Local forecast correction using rotation-invariant directional motion."""
import numpy as np
from scipy.special import expit,logit

LOGISTIC=['vector_base','vector_speed','vector_raw','vector_rotated','vector_weak','vector_strong',
          'vector_rich','vector_rich_base','vector_turn']
TREES=['vector_boost','vector_boost_base','vector_joint','vector_joint_base']
NAMES=LOGISTIC[:-1]+TREES+LOGISTIC[-1:]


def images(field,hour):
    idx=np.lexsort((hour,field))
    cut=(np.diff(field[idx])!=0)|(np.diff(hour[idx])!=0)
    return np.split(idx,np.flatnonzero(cut)+1)


def remove_drift(v,field,hour):
    out=v.copy()
    for ix in images(field,hour):
        if len(ix)>=6:
            # Leave out the focal velocity before subtracting each image's common motion.
            out[ix]-=(v[ix].sum(0)-v[ix])/(len(ix)-1)
    return out


def rotate(v,field,hour):
    out=np.empty_like(v)
    for ids in images(field,hour):
        out[ids]=v[np.roll(ids,1)]
    return out


def motion(v):
    """Four speeds, three smoothed cosines and three vector acceleration magnitudes."""
    out=np.empty((len(v),10))
    for start in range(0,len(v),8192):
        j=slice(start,start+8192)
        a=v[j]
        speed2=np.einsum('ijk,ijk->ij',a,a)
        dot=np.einsum('ijk,ijk->ij',a[:,1:],a[:,:-1])
        out[j,:4]=np.log1p(4.*np.sqrt(speed2))
        out[j,4:7]=dot/np.sqrt((speed2[:,1:]+.0025)*(speed2[:,:-1]+.0025))
        out[j,7:]=np.log1p(4.*np.linalg.norm(np.diff(a,axis=1),axis=2))
    return out


def anchor(z,hour,event,grid):
    p=np.full(len(z),np.nan)
    for cut in (24,36,48):
        eligible=(hour%2==0)&(hour+2<=cut)
        m=int(event[eligible].sum())
        b=m/int(eligible.sum())
        take=(grid>=cut)&(grid<(cut+12) if cut<48 else grid<=70)
        p[take]=(m*((z[take,3]+z[take,7])*.5)+16.*b)/(m+16.)
    if not np.isfinite(p).all():
        raise ValueError('Missing historical block')
    return p


def odds(p):
    return logit(np.clip(p,1.e-5,.99999))


def adjust(design,p,y,f,ridge):
    """Newton updates in the small coefficient space, leaving the query out of all moments."""
    n=len(y)
    if n!=len(f) or not n<len(p) or len(design)!=len(p):
        raise ValueError('Training and prediction sizes must agree')
    _,idx,count=np.unique(f,return_inverse=True,return_counts=True)
    wt=(n/len(count))/count[idx]
    center=wt@design[:n]/n
    x=np.ones((len(design),design.shape[1]+1))
    np.subtract(design,center,out=x[:,1:])
    sd=np.sqrt(np.einsum('ij,ij,i->j',x[:n,1:],x[:n,1:],wt)/n).clip(1.e-6)
    x[:,1:]/=sd
    np.clip(x,-4.,4.,out=x)
    offset=odds(p)
    train=x[:n]
    def objective(b):
        eta=offset[:n]+train@b
        return wt@(np.logaddexp(0.,eta)-y*eta)+.5*ridge*(b@b)
    b=np.zeros(x.shape[1])
    for step in range(50):
        prob=expit(offset[:n]+train@b)
        grad=train.T@(wt*(prob-y))+ridge*b
        if abs(grad).max()<2.e-7:
            break
        hessian=(train.T*(wt*prob*(1.-prob)))@train+ridge*np.eye(len(b))
        direction=np.linalg.solve(hessian,grad)
        size=1.
        old=objective(b)
        while objective(b-size*direction)>old-.0001*size*(grad@direction)+1.e-10:
            size*=.5
            if size<1.e-10:
                raise ArithmeticError('Newton line search failed')
        b-=size*direction
    else:
        raise ArithmeticError('Correction did not converge')
    query=expit(offset[n:]+np.clip(x[n:]@b,-np.log(4.),np.log(4.)))
    return query,dict(coef=b,center=center,scale=sd,ridge=np.array(ridge),gradient=abs(grad).max())


def linear_terms(name,x,f,z,p,turn,raw):
    if name.startswith('vector_rich'):
        cols=[odds(z),x[:,1:]]
        if name=='vector_rich':
            cols.append(turn)
    else:
        cols=[odds(p),odds(z[:,3])-odds(z[:,7])]
        if name!='vector_base':
            value=turn
            if name=='vector_speed':
                value=turn[:,:4]
            elif name=='vector_raw':
                value=raw
            elif name=='vector_rotated':
                value=rotate(turn,f,x[:,0])
            cols.append(value)
    return np.column_stack(cols)


def forecast(x,f,lag,v,z,p,library,monitor):
    n=len(lag)
    turn=motion(remove_drift(v,f,x[:,0]))
    raw=motion(v)
    y=lag>0
    predictions={}
    models={}
    for name in LOGISTIC:
        if 'rich' in name:
            monitor(name)
        design=linear_terms(name,x,f,z,p,turn,raw)
        ridge={'vector_weak':16.,'vector_strong':256.}.get(name,64.)
        predictions[name],models[name]=adjust(design,p,y,f[:n],ridge)
        del design
    for name in TREES:
        monitor(name)
        cols=[z,x[:,1:]] if name.endswith('_base') else [z,x[:,1:],turn]
        design=np.column_stack(cols)
        joint='joint' in name
        target=np.where(lag<0,2,y.astype(int)) if joint else y
        issued,state=library.learner(design[:n],target,f[:n],design[n:],160,joint=joint)
        predictions[name]=issued[:,1] if joint else issued
        models[name]=state
        del design,issued
    pred=np.column_stack([predictions[name] for name in NAMES])
    assert np.isfinite(pred).all() and pred.min()>=0 and pred.max()<=1
    return pred,models
