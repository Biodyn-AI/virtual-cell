"""Calibrate observation gains externally and infer an assay-independent RNA trajectory."""
import numpy as np

from .systems_mixture import basis
from .systems_noise import _infer, interpolate


def calibrate(sequence, array, genes):
    """Estimate the array response per sequencing log fold using two reference RNAs."""
    if len(set(genes))!=len(genes):
        raise ValueError('Ambiguous target')
    for sample in sequence,array:
        if len(set(sample['genes']))!=len(sample['genes']):
            raise ValueError('Ambiguous reference')
    symbols,left,right = np.intersect1d(sequence['genes'],array['genes'],return_indices=True)
    x,y = sequence['log2fc'][left],array['log2fc'][right]
    vx,vy = sequence['technical_var'][left],array['technical_var'][right]
    abundance = sequence['log2_mean'][left].mean(1)
    available = np.isfinite(np.stack([x,y,vx,vy,abundance,array['log2_mean'][right].mean(1)])).all(0)
    if available.sum()<100 or np.any(vx[available]<0) or np.any(vy[available]<0):
        raise ValueError('Insufficient paired measurements or invalid variance')
    symbols = symbols[available]
    x,y,vx,vy,abundance = (v[available] for v in (x,y,vx,vy,abundance))
    x -= np.median(x)
    y -= np.median(y)
    train = (vx<=.25)&(vy<=.25)&(abs(x)>=.25)&(abs(x)<=2.5)
    weight = 1./(.25**2+vx+vy)
    cov = weight*x*y
    energy = weight*(x**2-vx)
    total = energy[train].sum()
    if train.sum()<100 or not total>0:
        raise ValueError('Unidentified reference response')
    slope = float(np.clip(cov[train].sum()/total,.2,1.25))
    penalty = 100*total/train.sum()
    cuts = np.quantile(abundance[train],np.arange(1,8)/8.)
    groups = np.searchsorted(cuts,abundance)
    bins = []
    for group in range(8):
        mask = train & (groups==group)
        denom = energy[mask].sum()+penalty
        estimate = (cov[mask].sum()+slope*penalty)/denom if denom>0 else slope
        bins.append(float(np.clip(estimate,.2,1.25)))
    stratified = np.array(bins)[groups]
    residual = np.clip(y-stratified*x,-1.,1.)
    leverage = np.clip(x,-3.,3.)
    correction = residual*leverage/(leverage**2+4.+4.*(vx+vy))
    local = np.clip(stratified+train*correction,.2,1.25)
    maps = {name:np.full(len(genes),slope) for name in ('global','strata','local')}
    _,i,j = np.intersect1d(genes,symbols,return_indices=True)
    maps['strata'][i] = stratified[j]
    maps['local'][i] = local[j]
    return maps,dict(matched=len(symbols),training=int(train.sum()),slope=slope,bins=bins,
                     cutpoints=cuts.tolist(),aligned=len(i),individual=int(train[j].sum()))


def empirical_shape(y,error):
    """Remove expected measurement covariance before extracting response phases."""
    mask = np.isfinite(y).all(1)&(np.diagonal(error,axis1=1,axis2=2)<=.25).all(1)
    if mask.sum()<50:
        raise ValueError('Too few complete precise curves')
    v = y[mask]
    limit = np.maximum(.1,4*np.median(abs(v-np.median(v,axis=0)),axis=0)/.67449)
    clipped = np.clip(v,-limit,limit)
    moment = clipped.T@clipped/len(v)-np.mean(error[mask],axis=0)
    eigenvalue,vector = np.linalg.eigh((moment+moment.T)/2)
    if eigenvalue.max()<=0:
        return None
    projected = (vector*np.maximum(eigenvalue,0.))@vector.T
    return projected/np.diag(projected).mean()


def kinetic_shape(half,times):
    phases = basis(half,times)
    gram = phases@phases.transpose(0,2,1)
    return gram/np.diagonal(gram,axis1=1,axis2=2).mean(1)[:,None,None]


def sensor_prediction(training,errors,half,query,gains,destination,mode='observer'):
    """Infer a latent log change, then apply the held instrument's externally estimated gain."""
    clocks = np.concatenate([t for genes,t,y in training])
    group = np.repeat(np.arange(len(training)),[len(t) for genes,t,y in training])
    n,m = len(half),len(clocks)
    latent = np.empty((n,m))
    error = np.zeros((n,m,m))
    for k,((genes,t,y),noise,sensitivity) in enumerate(zip(training,errors,gains,strict=True)):
        if (sensitivity.shape!=(n,) or not np.isfinite(sensitivity).all() or np.any(sensitivity<=0)
                or y.shape!=(n,len(t)) or noise.shape!=(n,len(t),len(t))):
            raise ValueError('Invalid instrument response')
        latent[:,group==k] = y/sensitivity[:,None]
        error[np.ix_(np.arange(n),group==k,group==k)] = noise/sensitivity[:,None,None]**2
    kernel = kinetic_shape(half,clocks)
    if mode!='kinetic':
        learned = empirical_shape(latent,error)
        if learned is not None:
            if mode=='empirical':
                kernel = np.broadcast_to(learned,kernel.shape)
            else:
                kernel = .5*kernel+.4*learned+.1*np.equal.outer(clocks,clocks)
    shares = (.5,) if len(training)==1 else (0.,.5,.95)
    if mode=='low':
        shares = (.25,)
    if mode=='high':
        shares = (1.,)
    median,_ = _infer(latent,kernel,error,group,shares)
    return destination[:,None]*interpolate(median,clocks,query)
