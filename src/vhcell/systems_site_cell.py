"""Coupled modification, promoter, RNA and protein dynamics on the whole coding axis."""
import numpy as np

MODES = ('coupled','zero','half_step','no_site_feedback','no_dilution','no_assembly',
         'no_abundance','native_protein','no_stability','no_chromatin','shuffle_protein',
         'unit_protein','dundee','shuffle_complex')


def site_step(d,w,e,dilution,dt):
    # At basal occupancy 0.5 and time constant 2 min, the equilibrium deviation
    # solves 0=(W-E)/8-((W+E)/4+dilution)*delta.
    loss = .25*(w+e)+dilution
    target = .125*(w-e)/loss
    return d-np.expm1(-dt*loss)*(target-d)


def split(production,partners,ids):
    peer = np.exp2(partners@np.log2(production))
    short = .5*np.maximum(0.,production[ids]-peer)
    retained = production.copy()
    retained[ids] -= short
    return retained,short


def degrees(net,switch,sites,targets,links):
    return int(5*len(net.genes)+2*sites.n+sites.m+(links.getnnz(1)>0).sum()-len(sites.forced))


def integrate(net,switch,sites,targets,links,driver,minutes,mode='coupled',subdivide=1):
    """Update all pools at the same midpoint. The supplied upstream paths are clamped."""
    n = len(net.genes)
    if (mode not in MODES or len(minutes)<2 or minutes[0]!=0 or np.any(np.diff(minutes)<=0)
            or driver.shape[1]!=len(sites.forced)+1 or np.any(driver[0]!=0)
            or driver[-1,0]<minutes[-1] or not np.isfinite(driver).all()
            or np.any(np.diff(driver[:,0])<=0) or links.shape!=(n,n)
            or targets.shape!=(sites.m,) or (targets<0).any() or (targets>=n).any()
            or sites.n!=len(net.index) or (sites.p0,sites.tau)!=(.5,2.)
            or subdivide not in (1,2)):
        raise ValueError('Mismatched coupled inputs')
    ids = np.flatnonzero(links.getnnz(1)>0)
    partners = links[ids]
    np.testing.assert_allclose(np.asarray(partners.sum(1)).ravel(),1.,atol=1.e-12)
    speed = net.s[ids]+np.log(2)/120
    factor = net.s[ids]/speed
    cache = {}

    def amounts(retained,short):
        total = retained.copy()
        total[ids] += short
        return total

    def advance(initial,mid,forcing,dt):
        a,h,d,u,x,m,b,retained,short = mid
        a0,h0,d0,u0,x0,m0,b0,v0,y0 = initial
        if dt not in cache:
            cache[dt] = [-np.expm1(-dt*k) for k in (.2,1./60,net.processing,net.r,net.s,speed)]
        ar,hr,xr,mr,vr,yr = cache[dt]
        total = amounts(retained,short)
        drive = .7*(sites.signal@a+sites.feedback@d)
        if mode!='no_abundance':
            drive += .12*np.log2(total[net.index])
        updated = a0+ar*(np.tanh(drive)-a0)
        updated[sites.forced] = forcing
        production = b/net.q
        dilution = 0. if mode=='no_dilution' else (net.s[targets]*production[targets]/total[targets])
        w,e = sites.operations(a,h)
        delta = site_step(d0,w,e,dilution,dt)
        steady,relax = switch.equilibrium(np.exp2(net.drive(a,h)))
        promoter = u0-np.expm1(-dt*relax)*(steady-u0)
        switch.check(promoter)
        initiation = 1.+switch.g*(u-1.)
        binding = net.on*net.check(m,b)
        rate = binding+net.off
        bound = b0-np.expm1(-dt*rate)*(binding*m/rate-b0)
        if mode=='no_assembly':
            mature,new = production,0.
        else:
            mature,new = split(production,partners,ids)
        return (updated,h0+hr*(a-h0),delta,promoter,x0+xr*(initiation-x0),
                m0+mr*(x-m0),bound,v0+vr*(mature-v0),y0+yr*(factor*new-y0))

    def observe(state):
        a,h,d,u,x,m,b,retained,short = state
        if (np.max(abs(d))>=.5 or np.max(abs(a))>1. or np.max(abs(h))>1.
                or np.min(retained)<=0 or (short<0).any()):
            raise ArithmeticError('Unphysical cellular stock')
        protein = np.log2(amounts(retained,short))
        site = np.log1p(2*d)/np.log(2)
        return dict(activity=a,adaptation=h,site=site,site_abundance=site+protein[targets],
                    promoter=np.log2(u),precursor=np.log2(x),rna=np.log2(m),
                    engaged=np.log2(b/net.q),protein=protein,provisional=short,free=net.check(m,b))

    rest = np.ones(n)
    state = (np.zeros(sites.n),np.zeros(sites.n),np.zeros(sites.m),rest,rest,rest,net.q,
             rest,np.zeros(len(ids)))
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
    return arrays
