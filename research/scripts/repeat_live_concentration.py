"""Study 552. Aggregate hindsight bounds for a squared-probability budget."""
import numpy as np

TOL=1.e-10


def options(b,support):
    for source,eligible in [('support',support),('all',np.ones(len(b),bool))]:
        for band,allowed in [('middle',(b>=.03)&(b<.2)),('below',b<.2),
                             ('upper',b>=.03),('any',np.ones(len(b),bool))]:
            for fixed in (True,False):
                yield source+'_'+band+('_fixed' if fixed else '_free'),eligible&allowed,fixed


class Budget:
    """Retain group sufficient statistics, never individual hindsight probabilities."""
    def __init__(self,b,lag,f,h,eligible):
        if (b.ndim!=1 or not len(b) or any(t.shape!=b.shape for t in (lag,f,h,eligible))
                or not 0.<=b.min()<=b.max()<=1. or eligible.dtype!=bool):
            raise ValueError('Require aligned probabilities, eligibility and recording clocks')
        _,r=np.unique(f,return_inverse=True)
        self.nrec=int(r.max())+1
        self.sizes=np.array([np.bincount(r,minlength=self.nrec),
                             np.bincount(r[lag>=0],minlength=self.nrec)]).T
        if not self.sizes.min():raise ValueError('Empty recording in a scoring endpoint')
        cost=(b-(lag>0))**2*(~eligible)
        self.constant=np.array([np.bincount(r,cost),np.bincount(r,cost*(lag>=0))]).T
        keys,group=np.unique(np.stack((r[eligible],h[eligible]),axis=1),axis=0,return_inverse=True)
        self.rec=keys[:,0].astype(int)
        x=b[eligible];status=lag[eligible]
        self.n=np.bincount(group).astype(float)
        self.k=np.bincount(group,(status>0).astype(float))
        self.lost=np.bincount(group,(status<0).astype(float))
        self.total=np.bincount(group,x)
        self.energy=np.bincount(group,x*x)
        self.mean=self.total/self.n
        self.spread=np.bincount(group,(x-self.mean[group])**2)
        positive=self.energy>0.
        self.saturation=float(np.max(self.n[positive]/self.energy[positive],initial=1.))
        self.zero_events=int(self.k[~positive].sum())

    def score(self,scale,fixed):
        """Columns are complete and resolved Brier losses by recording."""
        if not scale>=1:raise ValueError('Squared budget multiplier must be at least one')
        n,k=self.n,self.k
        if fixed:
            x=self.mean.copy();z=self.mean.copy()
            use=(k>0)&(n>k)
            count=k[use];absent=n[use]-count
            x[use]=np.minimum(1.,self.total[use]/count)
            if np.isfinite(scale):
                extra=self.spread[use]+(scale-1.)*self.energy[use]
                ceiling=self.mean[use]+np.sqrt(extra*absent/(count*n[use]))
                x[use]=np.minimum(x[use],ceiling)
            z[use]=np.maximum(0.,(self.total[use]-count*x[use])/absent)
            if np.any(abs(k*x+(n-k)*z-self.total)>1.e-10):raise ArithmeticError('Total changed')
        else:
            z=np.zeros_like(n)
            x=(k>0).astype(float)
            if np.isfinite(scale):
                x=np.minimum(x,np.sqrt(scale*self.energy/np.maximum(k,1.)))
        if np.isfinite(scale) and np.any(k*x*x+(n-k)*z*z>scale*self.energy+1.e-10):
            raise ArithmeticError('Squared budget exceeded')
        full=k*(1.-x)**2+(n-k)*z*z
        part=full-self.lost*z*z
        costs=np.array([np.bincount(self.rec,v,minlength=self.nrec) for v in (full,part)]).T
        return (costs+self.constant)/self.sizes


def margin(score,draws,freq,best,omission):
    """Minimum of the 97.5% paired lower gain and all omission gains."""
    gap=best-draws@score
    if np.all(freq==1):
        k=int(np.ceil(.0125*len(gap)))-1
        lower=np.partition(gap,k)[k]
    else:
        order=gap.argsort()
        lower=gap[order[np.searchsorted(freq[order].cumsum(),.0125*freq.sum())]]
    return float(min(lower,np.min(omission-(score.sum()-score)/(len(score)-1))))


def bracket(value,saturation):
    """One bisection per tolerance endpoint so a plateau cannot imply false precision."""
    start=value(1.)
    end=value(saturation)
    if start>TOL:return {'status':'unit','fail':None,'pass':1.}
    if end< -TOL:return {'status':'impossible','fail':saturation,'pass':None}

    def boundary(sign):
        # For a failing endpoint keep a strictly negative witness on the left.
        good=(lambda d:d>=-TOL) if sign<0 else (lambda d:d>TOL)
        lo=hi=1.
        while hi<saturation and not good(value(hi)):
            lo=hi
            hi=min(saturation,2*hi)
        while hi-lo>1.e-7*hi:
            mid=(lo+hi)/2.
            if good(value(mid)):hi=mid
            else:lo=mid
        return lo if sign<0 else hi

    left=boundary(-1) if start< -TOL else None
    right=boundary(1) if end>TOL else None
    return {'status':'bracket' if right is not None else 'uncertain','fail':left,'pass':right}
