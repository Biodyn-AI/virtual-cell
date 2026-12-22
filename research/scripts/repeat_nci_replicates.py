"""Estimate the expected middle-dose deviation from historical single-agent curves."""
import numpy as np

ARMS=('replicate_none','replicate_middle','replicate_plain','replicate_rotated','replicate')


def summary(hist,dates,focal,x):
    """Treat acquisitions on one date as a single unit."""
    eligible=dates!=focal
    if not eligible.any():
        return np.zeros(6)
    curves=hist[eligible]
    days=dates[eligible]
    unique=np.unique(days)
    if len(unique)!=len(days):
        curves=np.stack([np.median(curves[days==day],axis=0) for day in unique])
    med=np.median(curves,axis=0)
    return np.array([*(x-med),med[2]-med[0],len(curves),np.median(abs(curves[:,1]-med[1]))])


def clean(middle,z,arm):
    u=z[:,:,1]
    n,d=z[:,:,4],z[:,:,5]
    flank=(z[:,:,0]+z[:,:,2])*.5
    level=np.clip(flank,np.minimum(0.,u),np.maximum(0.,u))
    if arm=='replicate_middle':
        level=np.zeros_like(u)
    w=n/(n+3.)/(1.+(d/12.)**2)
    if arm=='replicate_plain':
        w=.5*(n>0)
    return middle-w*(u-.5*level),w


def independent(x):
    return np.where(x.min(1)<0,x.min(1),np.minimum(x,100.).prod(1)/100.)


def features(middle,z,arm):
    if (arm not in ARMS or z.shape!=(len(middle),2,6) or
            not np.isfinite(z).all() or not np.isfinite(middle).all()):
        raise ValueError('Need matched and ordered single-agent inputs')
    if arm=='replicate_none':
        return np.empty((len(z),0))
    adjusted,w=clean(middle,z,arm)
    u=z[:,:,1]
    n,d=z[:,:,4],z[:,:,5]
    add=[u,adjusted-middle]
    common=[independent(adjusted)-independent(middle),adjusted.min(1)-middle.min(1)]
    if arm!='replicate_middle':
        f=(z[:,:,0]+z[:,:,2])*.5
        add.extend([f,u-f,z[:,:,2]-z[:,:,0],z[:,:,3]])
        ok=np.all(n>0,axis=1)
        common.extend([ok*f.mean(1),ok*abs(f[:,0]-f[:,1])])
    if arm!='replicate_plain':
        add.extend([n,d,w])
    bydrug=np.stack(add,axis=2)
    high=(middle==middle.max(1,keepdims=True)).astype(float)
    high/=high.sum(1,keepdims=True)
    return np.column_stack(((bydrug*high[:,:,None]).sum(1),(bydrug*(1-high[:,:,None])).sum(1),*common))
