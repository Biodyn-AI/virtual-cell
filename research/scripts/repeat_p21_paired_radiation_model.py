"""Six-hour native protein forecasts from sixteen paired, same-cell historical observations."""
import io
from itertools import product
import sys
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor,RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from repeat_p53_feedback import features,scales

HORIZON=6


def box_fit(design,observed,penalty,prior):
    """Solve four-coefficient per-cell ridge least squares over its small bounded active set."""
    gram=np.einsum('ntj,ntk->njk',design,design)+np.diag(penalty)
    rhs=np.einsum('ntj,nt->nj',design,observed)+penalty*prior
    best=np.full(len(design),np.inf);out=np.zeros_like(rhs)
    for status in product(*[(0,1)]*3,(0,1,2)):
        free=np.where(np.asarray(status)==1)[0];coef=np.zeros_like(rhs)
        if status[3]==2:coef[:,3]=1.
        if len(free):
            adjusted=rhs[:,free]-np.einsum('nij,nj->ni',gram[:,free,:],coef)
            coef[:,free]=np.linalg.solve(gram[:,free,:][:,:,free],adjusted[:,:,None])[:,:,0]
        ok=(coef>=-1e-12).all(axis=1)&(coef[:,3]<=1.+1e-12)
        err=np.einsum('nj,njk,nk->n',coef,gram,coef)-2*np.sum(rhs*coef,axis=1)
        changed=ok&(err<best);best[changed]=err[changed];out[changed]=coef[changed]
    return out


def p53_future(driver):
    t=np.arange(driver.shape[1]+HORIZON);n=driver.shape[1];phase=2*np.pi*t/5.5
    x=np.column_stack([np.ones(len(t)),np.cos(phase),np.sin(phase)])
    earlier=x[:n];weight=np.exp(-np.log(2)*(n-1-np.arange(n))/6.)
    beta=driver@np.linalg.solve(earlier.T@(earlier*weight[:,None])+np.diag([0,.5,.5]),earlier.T*weight).T
    delta=beta@(x[n:]-x[n-1]).T
    return np.clip(driver[:,-1,None]+delta*np.exp(-np.arange(1,HORIZON+1)/8)[None,:],0.,1.5)


def unit(driver):
    width=np.ptp(driver,axis=1);return np.divide(driver-driver.min(axis=1)[:,None],width[:,None],out=np.zeros_like(driver),where=width[:,None]>0)


def equation(z,driver,mode):
    # Fit the six-hour projection in baseline-subtracted native units. The last
    # coefficient is the hourly loss fraction and may remove at most all protein.
    low=z.min(axis=1);spread=scales(z);p=(z-low[:,None])/spread[:,None];u=unit(driver)
    if mode=='flat':u=np.zeros_like(u)
    elif mode=='shuffled':u=np.roll(u,1,axis=0)
    future=p53_future(u);u=np.column_stack([u,future]);lag=np.zeros_like(u)
    lag[:,0]=u[:,0]
    for j in range(1,u.shape[1]):lag[:,j]=.5*u[:,j]+.5*lag[:,j-1]
    rise=np.maximum(0,np.diff(u,axis=1,prepend=u[:,:1]));n=p.shape[1]
    if mode=='level_only':rise[:]=0
    rows=np.stack([np.ones_like(p[:,:-1]),lag[:,:n-1],rise[:,:n-1],-p[:,:-1]],axis=2)
    diff=np.diff(p,axis=1);pen=np.array([.05,.5,.5,1.]);prior=np.array([0.,0.,0.,1-np.exp(-1/8)])
    if mode=='fixed_clearance':
        diff=diff-prior[3]*rows[:,:,3];rows[:,:,3]=0
    coef=box_fit(rows,diff,pen,prior);val=p[:,-1].copy()
    for j in range(n-1,n-1+HORIZON):val=np.maximum(0.,(1-coef[:,3])*val+coef[:,0]+coef[:,1]*lag[:,j]+coef[:,2]*rise[:,j])
    return low+spread*val


def supervised(z,u,field,mode):
    def design(p,d):
        f=features(p,field)
        if mode=='shuffled':d=np.roll(d,1,axis=0)
        v=unit(d)
        if mode in ('both','both_clock','shuffled'):
            f=np.column_stack([f,v[:,-6:],v[:,-1]-v[:,-3],v.mean(axis=1),v[:,-3:].mean(axis=1),d[:,-1]/np.maximum(scales(d),1e-8)])
        if 'clock' in mode:
            k=p.shape[1];f=np.column_stack([f,np.full(len(p),k),np.full(len(p),np.sin(2*np.pi*k/5.5)),np.full(len(p),np.cos(2*np.pi*k/5.5))])
        return f
    inputs=[];responses=[]
    for n in range(6,z.shape[1]-HORIZON+1):
        x=z[:,:n];inputs.append(design(x,u[:,:n]));responses.append((z[:,n+HORIZON-1]-x[:,-1])/scales(x))
    a=np.concatenate(inputs);b=np.concatenate(responses);q=design(z,u);bank={}
    methods={'ridge':Ridge(10.),'boost':HistGradientBoostingRegressor(loss='absolute_error',max_iter=65,max_leaf_nodes=15,min_samples_leaf=20,random_state=82)}
    if mode in ('p21','both'):
        methods.update(trees=ExtraTreesRegressor(n_estimators=48,max_depth=14,min_samples_leaf=8,n_jobs=1,random_state=82),forest=RandomForestRegressor(n_estimators=32,max_depth=14,min_samples_leaf=8,n_jobs=1,random_state=82))
        for k in (8,24,64):methods['analog'+str(k)]=KNeighborsRegressor(n_neighbors=min(len(b),k),weights='distance',n_jobs=1)
    for name,model in methods.items():bank[mode+'_'+name]=z[:,-1]+scales(z)*model.fit(a,b).predict(q)
    return bank


def forecast(z,u,field):
    last=z[:,-1];median=np.median(z,axis=1);bank={'persistence':last,'mean':z.mean(axis=1),'recent_mean':z[:,-4:].mean(axis=1),'recent_median':np.median(z[:,-4:],axis=1),'relaxation':median+(last-median)*np.exp(-HORIZON/8.)}
    for span in (2,4,8):
        slope=(last-z[:,-span])/(span-1)
        for damp in (.25,.5,1.):bank[f'slope_{span}_{damp}']=last+HORIZON*damp*slope
    for period in (5,6,7,8):
        ix=-1+HORIZON-period
        if ix>=0:ix-=period
        bank[f'season_{period}']=z[:,ix];bank[f'anchored_season_{period}']=.5*(last+z[:,ix])
    for mode in ('p21','both','p21_clock','both_clock','shuffled'):bank.update(supervised(z,u,field,mode))
    for mode in ('driven','flat','shuffled','fixed_clearance','level_only'):
        y=equation(z,u,mode);bank['equation_'+mode]=y;bank['blend_'+mode]=.5*(y+bank['both_boost'])
    bank['blend_no_p53']=.5*(bank['equation_flat']+bank['p21_boost']);bank['blend_shuffled_both']=.5*(bank['equation_shuffled']+bank['shuffled_boost'])
    return bank


if __name__=='__main__':
    with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as p:bank=forecast(p['early'],p['upstream'],p['field']);ids=p['ids']
    stream=io.BytesIO();np.savez_compressed(stream,ids=ids,names=np.array(list(bank)),values=np.column_stack(list(bank.values())));sys.stdout.buffer.write(stream.getvalue())
