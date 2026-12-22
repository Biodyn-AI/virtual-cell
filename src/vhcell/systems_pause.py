"""A signal-dependent pause and length-dependent transcription inside the 731 feedback loop."""
import numpy as np

from .systems_site_cell import site_step, split
from .systems_translation_cell import Transit, total_protein

MODES = ('coupled','zero','half_step','fixed','instant','median','shuffle','fast','slow','legacy')


def travel_minutes(span,valid,mode):
    if not valid.any() or not np.isfinite(span[valid]).all() or (span[valid]<=0).any():
        raise ValueError('Invalid reference spans')
    median = np.median(span[valid])
    size = np.where(valid,span,median)
    if mode=='median':
        size.fill(median)
    if mode=='shuffle':
        size = np.random.default_rng(1022).permutation(size)
    return size/dict(fast=4000.,slow=1000.).get(mode,2000.)


def pause_step(paused,initiation,release,dt):
    exit_rate = .5*(1+release)
    return paused-np.expm1(-dt*exit_rate/10.)*(initiation/exit_rate-paused)


def transit(initial,inlet,minutes,dt):
    """For a constant inlet each row is a truncated Poisson convolution."""
    x = 4*dt/minutes
    decay = np.exp(-x)
    diff = initial-inlet[:,None]
    answer = inlet[:,None]+decay[:,None]*diff
    for lag in (1,2,3):
        decay = decay*(x/lag)
        answer[:,lag:] += decay[:,None]*diff[:,:-lag]
    return answer


# Keep the 731 simultaneous exponential midpoint update and observation convention.
def integrate(net,switch,sites,targets,links,length,loading,driver,minutes,travel,mode='coupled',subdivide=1):
    """Simultaneous exponential midpoint steps for the network and age compartments."""
    n = len(net.genes)
    if (mode not in MODES or len(minutes)<2 or minutes[0]!=0 or np.any(np.diff(minutes)<=0)
            or driver.shape[1]!=len(sites.forced)+1 or np.any(driver[0]!=0)
            or driver[-1,0]<minutes[-1] or not np.isfinite(driver).all()
            or np.any(np.diff(driver[:,0])<=0) or links.shape!=(n,n)
            or targets.shape!=(sites.m,) or (targets<0).any() or (targets>=n).any()
            or sites.n!=len(net.index) or (sites.p0,sites.tau)!=(.5,2.) or subdivide not in (1,2)):
        raise ValueError('Mismatched coupled inputs')
    ids = np.flatnonzero(links.getnnz(1)>0)
    partners = links[ids]
    np.testing.assert_allclose(np.asarray(partners.sum(1)).ravel(),1.,atol=1.e-12)
    engine = Transit(length,loading,net.s,ids,'coupled')
    cache = {}

    def advance(initial,mid,forcing,dt):
        a,h,d,u,x,m,z,short,paused,stages = mid
        a0,h0,d0,u0,x0,m0,z0,y0,p0,t0 = initial
        if dt not in cache:
            cache[dt] = [-np.expm1(-dt*k) for k in (.2,1./60,net.processing,net.r)]
        ar,hr,xr,mr = cache[dt]
        total = total_protein(z,short,ids,engine.share)
        drive = .7*(sites.signal@a+sites.feedback@d)
        drive += .12*np.log2(total[net.index])
        updated = a0+ar*(np.tanh(drive)-a0)
        updated[sites.forced] = forcing
        dilution = net.s[targets]*(1.+z[targets,7])/total[targets]
        w,e = sites.operations(a,h)
        delta = site_step(d0,w,e,dilution,dt)
        potential = np.exp2(net.drive(a,h))
        steady,relax = switch.equilibrium(potential)
        promoter = u0-np.expm1(-dt*relax)*(steady-u0)
        switch.check(promoter)
        initiation = 1.+switch.g*(u-1.)
        release = 1. if mode=='fixed' else potential
        waiting = pause_step(p0,initiation,release,dt)
        flux = release*paused
        moving = transit(t0,flux,travel,dt)
        if min(waiting.min(),moving.min())<=0:
            raise ArithmeticError('Nonpositive transcription pool')
        completed = flux if mode=='instant' else stages[:,-1]
        if mode=='legacy':
            completed = initiation
        diverted = split(1.+z[:,8],partners,ids)[1]
        translated,new = engine.advance(z0,y0,m,diverted,dt)
        return (updated,h0+hr*(a-h0),delta,promoter,x0+xr*(completed-x0),
                m0+mr*(x-m0),translated,new,waiting,moving)

    def observe(state):
        a,h,d,u,x,m,z,short,paused,stages = state
        if np.max(abs(d))>=.5 or np.max(abs(a))>1. or np.max(abs(h))>1.:
            raise ArithmeticError('Unphysical cellular stock')
        protein = np.log2(total_protein(z,short,ids,engine.share))
        site = np.log1p(2*d)/np.log(2.)
        return dict(activity=a,adaptation=h,site=site,site_abundance=site+protein[targets],
                    pause=np.log2(paused),travel=np.log2(stages),
                    promoter=np.log2(u),precursor=np.log2(x),rna=np.log2(m),
                    translation=np.log2(1.+z[:,:8]),young=np.log2(1.+z[:,8]),
                    mature=np.log2(1.+z[:,9]),provisional=(1.-engine.share[ids])*short,
                    protein=protein)

    rest = np.ones(n)
    state = (np.zeros(sites.n),np.zeros(sites.n),np.zeros(sites.m),rest,rest,rest,
             np.zeros((n,10)),np.zeros(len(ids)),rest,np.ones((n,4)))
    observations = [observe(state)]
    boundaries = np.union1d(minutes,driver[:,0])
    boundaries = boundaries[boundaries<=minutes[-1]]
    signals = np.stack([np.interp(boundaries,driver[:,0],x) for x in driver[:,1:].T],1)
    if mode=='zero':
        signals.fill(0.)
    for i,stop in enumerate(boundaries[1:]):
        start = boundaries[i]
        maxstep = .25 if start<12 else .5 if start<60 else 1.
        steps = int(np.ceil((stop-start)/maxstep))*subdivide
        dt = (stop-start)/steps
        slope = (signals[i+1]-signals[i])/steps
        for j in range(steps):
            mid = advance(state,state,np.tanh(.5*(signals[i]+(j+.5)*slope)),dt/2)
            state = advance(state,mid,np.tanh(.5*(signals[i]+(j+1)*slope)),dt)
        if stop in minutes:
            observations.append(observe(state))
    arrays = {k:np.stack([item[k] for item in observations]) for k in observations[0]}
    if len(observations)!=len(minutes) or any(not np.isfinite(v).all() for v in arrays.values()):
        raise ArithmeticError('Incomplete trajectory')
    diagnostic = {k:float(getattr(engine,k)) for k in ('mass','minimum','free_min','free_max')}
    return arrays,diagnostic
