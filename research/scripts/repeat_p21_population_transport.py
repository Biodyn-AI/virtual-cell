"""Forecast cellular p21 by separating population intensity from rank changes across cells."""
import numpy as np
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors
from repeat_p21_probability109 import LEVELS,boost_quantiles
from repeat_p21_published_hill import kalman,transfer
from repeat_p53_feedback import scales


def population_ranks(z):
    return (rankdata(z,axis=0,method='average')-.5)/len(z)


def rank_features(r):
    current=r[:,-1]
    return np.column_stack((current,current-r[:,-2],current-r[:,-3],current-r[:,-5],current-r[:,0],
                            current-r.mean(1),r.max(1)-r.min(1),np.std(np.diff(r,axis=1),axis=1)))


def predict_ranks(train,deltas,donor_ids,query,query_ids,initial,neighbors=64):
    """Exclude the query nucleus's earlier windows from its local donor population."""
    n_dup=int(np.bincount(donor_ids).max())
    tree=NearestNeighbors(n_neighbors=min(neighbors+n_dup,len(train)),n_jobs=1).fit(train)
    nearest=tree.kneighbors(query,return_distance=False)
    allowed=donor_ids[nearest]!=query_ids[:,None]
    k=min(neighbors,int(allowed.sum(1).min()))
    if k<1:raise ValueError('No independent neighboring cell')
    selected=nearest[allowed&(allowed.cumsum(1)<=k)].reshape(len(query),k)
    return np.clip(initial[:,None]+np.quantile(deltas[selected],LEVELS,axis=1).T,0.,1.)


def marginal_curves(observed):
    """Forecast each population percentile and rearrange to monotonic intensity curves."""
    n=observed.shape[1];width=scales(observed);z=(observed-observed[:,:1])/width[:,None]
    constant=np.zeros((len(z),n+6));last=observed[:,-1]
    proposals=[];scores=[];trends=[];scores_trend=[]
    for process in (.015,.07,.25):
        for noise in (.05,.18):
            delta,criterion=kalman(z,constant,.265,.2546,process,noise,True)
            proposals.append(delta);scores.append(criterion)
            state=np.column_stack([z[:,0],np.zeros(len(z))]);cov=np.diag([noise**2,1.]);penalty=np.zeros(len(z))
            flow=np.array([[1.,1.],[0.,1.]])
            for t in range(1,n+6):
                state=state@flow.T
                if t<n:
                    cov=flow@cov@flow.T+np.diag([0.,process**2]);e=z[:,t]-state[:,0]
                    var=cov[0,0]+noise**2;gain=cov[:,0]/var
                    state+=e[:,None]*gain;cov-=np.outer(gain,cov[0].copy());penalty+=np.log(var)+e*e/var
            trends.append(state[:,0]-z[:,-1]);scores_trend.append(penalty)
    def average(forecast,criterion):
        risk=np.stack(criterion);p=np.exp(-.5*(risk-risk.min(0)))
        return last+width*(p*np.stack(forecast)).sum(0)/p.sum(0)
    raw={'static':last,'damped_drift':last+observed[:,-1]-observed[:,-4],
         'local_linear':average(trends,scores_trend),'published_turnover':average(proposals,scores)}
    return {k:np.sort(v) for k,v in raw.items()}


def invert(ranks,grid,curve):
    return np.interp(ranks,grid,curve)


def forecast(z):
    cells,stop=z.shape;idx=np.arange(cells);grid=np.linspace(0,1,257)
    r=population_ranks(z);quantiles=np.quantile(z,grid,axis=0)
    marginal=marginal_curves(quantiles);design=[];future=[];absolute=[];earlier=[];risk={k:[] for k in marginal}
    def raw_features(prefix,rr):
        w=scales(prefix);relative=(prefix[:,-1,None]-prefix[:,-5:])/w[:,None]
        return np.column_stack([rank_features(rr),relative,prefix[:,-1]/w,w/np.median(w)])
    for cutoff in range(6,stop-6+1):
        history=z[:,:cutoff];rp=r[:,:cutoff]
        design.append(rank_features(rp));future.append(r[:,cutoff+5]-rp[:,-1])
        absolute.append((z[:,cutoff+5]-history[:,-1])/scales(history));earlier.append(raw_features(history,rp))
        values=marginal_curves(quantiles[:,:cutoff])
        spread=max(1e-10,np.quantile(quantiles[:,cutoff+5],.9)-np.quantile(quantiles[:,cutoff+5],.1))
        for k,v in values.items():risk[k].append(np.abs(v-quantiles[:,cutoff+5]).mean()/spread)
    best=min(risk,key=lambda k:np.mean(risk[k]));marginal['earlier_selected']=marginal[best]
    train=np.concatenate(design);deltas=np.concatenate(future);query=rank_features(r)
    mu=np.median(train,axis=0);sd=np.maximum(.02,np.quantile(train,.9,axis=0)-np.quantile(train,.1,axis=0))
    analog=predict_ranks((train-mu)/sd,deltas,np.tile(idx,len(design)),(query-mu)/sd,idx,r[:,-1])
    # Boosting uses receiving histories only. The six-hour earlier training labels of
    # a cell are permissible observations at the common issuance time.
    boosted=np.clip(r[:,-1,None]+boost_quantiles(train,deltas,query),0,1)
    ranks={'knn':analog,'rank_boost':boosted,'ensemble':.5*(analog+boosted),
           'fixed':np.repeat(r[:,-1,None],len(LEVELS),axis=1)}
    direct=boost_quantiles(np.concatenate(earlier),np.concatenate(absolute),raw_features(z,r))
    output={'direct_rank_fluorescence_boost':z[:,-1,None]+scales(z)[:,None]*direct}
    for how,v in ranks.items():
        for model,curve in marginal.items():output[how+'/'+model]=invert(v,grid,curve)
    return {'forecasts':np.stack(list(output.values()),axis=1),'names':np.array(list(output)),
            'rank_names':np.array(list(ranks)),'ranks':np.stack(list(ranks.values()),axis=1),
            'marginal_names':np.array(list(marginal)),'marginals':np.stack(list(marginal.values())),
            'grid':grid,'earlier_selected':np.array(best)}
