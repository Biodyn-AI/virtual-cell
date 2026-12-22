"""Small normal-equation diagnostics for changes in forecast calibration."""
import numpy as np
from scipy.spatial.distance import cdist

GRID=np.unique(np.r_[np.arange(16),np.round(np.geomspace(16,2048,49))]).astype(int)
WIDTHS=np.diff(np.log1p(GRID))
MARKERS=('CD4','CD8','CD14','CD19','CD56','CD45RA','HLA-DR')
VISIBLE=('CD3','CD20','CD25','CD27','CD45RO','CD69','CD57','CD127','TIGIT','CD226',
         'CD279','CD103','CD107a','CD155','CD275','CD154','ICOS','CCR6','CXCR5','CD1c')
BACKGROUND=('median','empty','mean','total','lower')
STAGES=('proxy112','net128','forest')
SITES=('MGB','Newcastle','Chongqing','HCC')


def observed(y):
    return y[...,None]<=GRID[:-1]


def roster():
    shape=[('shape','intercept')]
    capture=[('background',s) for s in BACKGROUND]
    state=[('state',s+'_'+m) for s in ('mean','spread') for m in MARKERS]
    visible=[('visible',s+'_'+m) for s in ('standard','absent') for m in VISIBLE]
    radius=[('reference','distance')]
    shift=shape+capture+state+visible+radius
    tilt=shape+capture+[('state','own_mean'),('state','own_spread')]+radius
    cut=[('bands',k+'_'+band) for k in ('shift','tilt') for band in ('zero','one_to_three','four_to_fifteen')]
    return ([(g,'shift_'+k) for g,k in shift]+[(g,'tilt_'+k) for g,k in tilt]+
            [('shape','quadratic')]+cut+[('reference','marginal'),('reference','nearest8')])


def support(query,x,y):
    # Ties are settled by the original reference order.
    distance=cdist(query,x,'sqeuclidean')/x.shape[1]
    near=np.argsort(distance,axis=1,kind='stable')[:,:8]
    radius=np.sqrt(np.take_along_axis(distance,near,axis=1).mean(1))
    marginal=np.broadcast_to(observed(y).mean(0),(len(query),y.shape[1],64))
    nearest=observed(y)[near].mean(1)
    return marginal,nearest,radius


def scaled(x,floor=.1):
    return ((x-x.mean(0))/x.std(0).clip(floor)).clip(-4,4)


def prepare(x,y,proxy):
    if x.shape!=(896,20) or y.shape!=(128,7): raise ValueError('Historical panel required')
    log=np.log1p(x.astype(float))
    z=scaled(log,.30)
    context=scaled(np.column_stack([np.median(log-log.mean(0),axis=1),(x==0).mean(1),
                                    log.mean(1),np.log1p(x.astype(float).sum(1)),np.quantile(z,.25,axis=1)]))
    visible=np.column_stack([z,(x==0)-(x==0).mean(0)])
    if proxy:
        block=np.arange(128)//16
        groups=[support(z[:128][block==j],z[:128][block!=j],y[block!=j]) for j in range(8)]
        marginal,nearest,radius=map(np.concatenate,zip(*groups))
        section=slice(128)
    else:
        marginal,nearest,radius=support(z[128:],z[:128],y)
        section=slice(128,None)
    return context[section],visible[section],marginal,nearest,radius


def state(p):
    m=(1-p)@WIDTHS
    v=(p*(1-p))@WIDTHS
    values=np.column_stack([m,v])
    groups=values.reshape(-1,16,14)
    return ((groups-groups.mean(1,keepdims=True))/np.repeat([1.,.25],7)).reshape(-1,14).clip(-4,4)


def features(x,y,p,j,cache=None,levels=None):
    if cache is None: cache=prepare(x,y,len(p)==128)
    if levels is None: levels=state(p)
    context,visible,marginal,nearest,radius=cache
    a=np.column_stack([np.ones(len(p)),context,levels,visible,radius])
    b=np.column_stack([np.ones(len(p)),context,levels[:,[j,7+j]],radius])
    f=p[:,j]
    s=f*(1-f)
    t=s*(2*f-1)
    d=[s,t,s*(6*f*f-6*f+1)]
    for base in (s,t):
        d.extend([base*(GRID[:-1]==0),base*((GRID[:-1]>=1)&(GRID[:-1]<=3)),
                  base*((GRID[:-1]>=4)&(GRID[:-1]<=15))])
    d.extend([marginal[:,j]-f,nearest[:,j]-f])
    return a,b,np.stack(d,axis=2)


def cross(a,b,d,r):
    # Factor the two cell-dependent feature blocks to avoid a full design matrix.
    all_terms=np.concatenate([d,r[:,:,None]],axis=-1)
    local=all_terms.swapaxes(1,2)@(all_terms*WIDTHS[None,:,None])
    g=np.zeros((a.shape[1]+b.shape[1]+local.shape[-1]-2,)*2)
    bands=[slice(0,a.shape[1]),slice(a.shape[1],a.shape[1]+b.shape[1]),slice(a.shape[1]+b.shape[1],None)]
    for i,x in enumerate((a,b)):
        for j,y in enumerate((a,b)):
            g[bands[i],bands[j]]=x.T@(y*local[:,i,j,None])
        g[bands[i],bands[-1]]=x.T@local[:,i,2:]
        g[bands[-1],bands[i]]=g[bands[i],bands[-1]].T
    g[bands[-1],bands[-1]]=local[:,2:,2:].sum(0)
    return g/len(r)


def summarize(p,y,x,ref,cache):
    p=np.asarray(p,dtype=float)
    if p.shape!=(len(y),7,64) or p.min()<0 or p.max()>1 or not np.isfinite(p).all() or np.diff(p,axis=2).min()<0:
        raise ValueError('Invalid forecast')
    features_by_cell=state(p)
    residual=observed(y)-p
    g=np.stack([cross(*features(x,ref,p,j,cache,features_by_cell),residual[:,j]) for j in range(7)])
    info=np.stack([(residual@WIDTHS).mean(0),residual[:,:,0].mean(0),
                   abs(residual.mean(0)@WIDTHS),abs(residual.mean(0)[:,0]),
                   ((p*(1-p))@WIDTHS).mean(0)],axis=1)
    return g,info
