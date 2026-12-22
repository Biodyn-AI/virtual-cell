"""Six-hour p21 predictive distributions from historical cells and past receiving traces."""
import io
import sys
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from repeat_p53_feedback import features,scales
from repeat_p21_paired_radiation_model import p53_future

HORIZON=6
LEVELS=np.arange(1,10)/10


def forcing_fit(target,driver,weight):
    """Project each row onto the nonnegative cone spanned by constant and driver."""
    total=weight.sum();mu=driver@weight/total;center=driver-mu
    mean=target@weight/total;variance=center@(weight*center)
    slope=target@(weight*center)/variance if variance>1e-14 else np.zeros(len(target))
    intercept=mean-mu*slope
    # In two dimensions the optimum is the unconstrained solution or one of the two axes.
    axis=np.maximum(0,target@(driver*weight)/max(1e-14,driver@(weight*driver)))
    a=np.stack([intercept,np.maximum(0,mean),np.zeros(len(mean))])
    b=np.stack([slope,np.zeros(len(mean)),axis])
    error=np.sum((target[None,:,:]-a[:,:,None]-b[:,:,None]*driver)**2*weight,axis=2)
    error[(a<0)|(b<0)]=np.inf
    winner=error.argmin(axis=0);row=np.arange(len(target))
    return a[winner,row],b[winner,row]


def physical(signal,templates):
    """Return end changes in units of each cell's earlier fluorescence range."""
    size=signal.shape[1];width=scales(signal)
    z=(signal-signal.min(1)[:,None])/width[:,None]
    history=templates[:,:size]
    drive=np.column_stack([history,p53_future(history)])
    weight=2.**(-(size-2-np.arange(size-1))/4)
    output={}
    for mode in ('forced','flat'):
        curves=[np.zeros(size+HORIZON)] if mode=='flat' else [
            v[np.maximum(0,np.arange(len(v))-delay)] for v in drive for delay in (0,2)]
        model_loss=[];terminal=[]
        for curve in curves:
            for half in (2,6,16,48):
                retention=2.**(-1/half)
                # The exact one-hour solution under piecewise constant forcing has
                # an intercept and gain that absorb its common integration factor.
                response=z[:,1:]-retention*z[:,:-1]
                a,b=forcing_fit(response,curve[:size-1],weight)
                error=response-a[:,None]-b[:,None]*curve[:size-1]
                model_loss.append(np.average(np.abs(error),axis=1,weights=weight))
                predicted=z[:,-1].copy()
                for time in range(size-1,size-1+HORIZON):
                    predicted=retention*predicted+a+b*curve[time]
                terminal.append(predicted-z[:,-1])
        loss=np.asarray(model_loss);prob=np.exp(-8*(loss-loss.min(0)))
        output[mode]=(prob*np.asarray(terminal)).sum(0)/prob.sum(0)
    return output


def covariates(z,templates):
    # All trained competitors can see the same donor-template projections.
    current=physical(z,templates)
    field=np.zeros(len(z),dtype=int)
    return np.column_stack([features(z,field),z[:,-1]/scales(z),
                            current['forced'],current['flat']]),current


def boost_quantiles(train,y,query):
    values=[]
    for level in LEVELS:
        model=HistGradientBoostingRegressor(loss='quantile',quantile=level,max_iter=65,
            max_leaf_nodes=15,min_samples_leaf=20,early_stopping=False,random_state=109)
        values.append(model.fit(train,y).predict(query))
    return np.sort(np.column_stack(values),axis=1)


def receiving(z,templates):
    designs=[];labels=[]
    for stop in range(6,z.shape[1]-HORIZON+1):
        history=z[:,:stop]
        designs.append(covariates(history,templates)[0])
        labels.append((z[:,stop+HORIZON-1]-history[:,-1])/scales(history))
    x,centers=covariates(z,templates)
    return dict(x=x,**centers,receiving_boost=boost_quantiles(np.concatenate(designs),np.concatenate(labels),x),
                slope=(z[:,-1]-z[:,-4])*2./scales(z),last=z[:,-1],scale=scales(z))


def historical(x,y,site,fold):
    member={k:np.full((len(y),size),np.nan) for k,size in [('ridge',1),('neighbors',9),('historical_boost',9)]}
    for cutoff in (*range(3),-1):
        historical=(site<2)&np.isfinite(y)
        train=historical&(fold!=cutoff) if cutoff>=0 else historical
        query=(site<2)&(fold==cutoff) if cutoff>=0 else site>=2
        if not query.any():continue
        mu=x[train].mean(0);sd=x[train].std(0)
        norm=(x-mu)/np.where(sd>1e-10,sd,1.)
        k=min(64,int(train.sum()))
        neighbor=NearestNeighbors(n_neighbors=k,n_jobs=1).fit(norm[train])
        idx=neighbor.kneighbors(norm[query],return_distance=False)
        member['neighbors'][query]=np.quantile(y[train][idx],LEVELS,axis=1).T
        member['historical_boost'][query]=boost_quantiles(x[train],y[train],x[query])
        member['ridge'][query,0]=Ridge(10.).fit(norm[train],y[train]).predict(norm[query])
    return member


def lab_weights(sites):
    unique,counts=np.unique(sites,return_counts=True)
    return np.array([1./(len(unique)*counts[np.searchsorted(unique,s)]) for s in sites])


def empirical_errors(distribution,y,site,fold):
    """Recalibrate each decile using only other historical folds; give labs equal weight."""
    answer=np.empty_like(distribution,dtype=float)
    for cutoff in (*range(3),-1):
        train=(site<2)&np.isfinite(y)&((fold!=cutoff) if cutoff>=0 else True)
        query=(site<2)&(cutoff==fold) if cutoff>=0 else site>=2
        if not query.any():continue
        w=lab_weights(site[train]);err=y[train,None]-distribution[train]
        corrections=[]
        for j,level in enumerate(LEVELS):
            order=np.argsort(err[:,j],kind='stable')
            corrections.append(np.interp(level,np.cumsum(w[order])-.5*w[order],err[order,j]))
        answer[query]=np.sort(distribution[query]+np.array(corrections),axis=1)
    return answer


def weights(cube,y,site):
    mass=lab_weights(site);equal=np.full(cube.shape[1],1./cube.shape[1])
    def objective(w):
        predictions=np.einsum('nmq,m->nq',cube,w)
        diff=y[:,None]-predictions
        per_cell=np.maximum(LEVELS*diff,(LEVELS-1)*diff).mean(1)
        derivative=(diff<0).astype(float)-LEVELS
        gradient=np.einsum('n,nq,nmq->m',mass,derivative,cube)/len(LEVELS)
        return mass@per_cell+.002*np.sum((w-equal)**2),gradient+.004*(w-equal)
    fitted=minimize(objective,equal,jac=True,method='SLSQP',bounds=[(0,1)]*len(equal),
        constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],
        options=dict(maxiter=500,ftol=1e-12))
    w=fitted.x
    if not fitted.success or not np.isfinite(w).all() or abs(w.sum()-1)>1e-8:
        raise ValueError(f'Unable to fit simplex weights: {fitted.message}')
    return w


if __name__=='__main__':
    with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as b:
        if sys.argv[1]=='receiving':output=receiving(b['early'],b['templates'])
        elif sys.argv[1]=='historical':output=historical(b['x'],b['y'],b['site'],b['fold'])
        else:raise ValueError('Unknown issuing operation')
        output['ids']=b['ids']
    stream=io.BytesIO();np.savez_compressed(stream,**output);sys.stdout.buffer.write(stream.getvalue())
