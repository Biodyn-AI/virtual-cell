"""Bidirectional coupling of signaling, transcription, ribosome transit and protein age."""
import numpy as np

from .systems_ribosome_transit import Cell, transition
from .systems_site_cell import site_step, split

MODES = ('coupled','zero','half_step','no_competition','no_crowding','instant',
         'no_assembly','no_abundance','no_site_feedback','no_dilution',
         'constant','uncalibrated','shuffle','equal_length')
MATURATION = np.log(2.)/120.


class Transit:
    """Exponentiate the translation chain once per distinct time step."""
    def __init__(self,length,loading,loss,ids,mode):
        if (length.shape!=loss.shape or loading.shape!=loss.shape or
                not np.isfinite([length,loading,loss]).all() or np.min([length,loading,loss])<=0):
            raise ValueError('Invalid translation parameters')
        self.loss,self.ids,self.mode = loss,ids,mode
        self.limit = np.minimum(.8,10.*loading/length) if mode!='no_crowding' else 0.
        self.weight = loading/loading.sum()
        self.share = loss/(loss+MATURATION)
        # Assembly diversion is explicit here. Disable the old complex-wide age penalty.
        self.cell = Cell(length,loading,np.ones(len(loss)),np.log(2.)/loss,
                         np.zeros(len(loss),bool),np.ones(len(loss),bool))
        self.operators = {}
        self.mass = 0.
        self.free_min = self.free_max = self.minimum = 1.

    def coefficients(self,dt):
        if dt not in self.operators:
            label = 'no_transit' if self.mode=='instant' else 'transit'
            op,average,_ = transition(self.cell,dt,label)
            from_start = average*self.weight[:,None]
            from_input = (1.-average.sum(1))*self.weight
            slow = -np.expm1(-self.loss[self.ids]*dt)
            fast = -np.expm1(-(self.loss[self.ids]+MATURATION)*dt)
            self.operators[dt] = op,1.-op.sum(2),from_start,from_input,slow,fast
        return self.operators[dt]

    def advance(self,initial,short,rna,diverted,dt):
        op,inlet,a,b,slow,fast = self.coefficients(dt)
        request = rna/(1.+self.limit*(rna-1.))
        inherited = np.einsum('ij,ij->',a,initial[:,:8])
        free = 1. if self.mode=='no_competition' else (
            (.25+.75*(b.sum()-inherited))/(.25+.75*(b@request)))
        current = free*request-1.
        residual = .25*(free-1.)+.75*(inherited+b@current)
        self.mass = max(self.mass,abs(float(residual)))
        self.free_min,self.free_max = min(self.free_min,free),max(self.free_max,free)
        z = np.einsum('ijk,ik->ij',op,initial)+inlet*current[:,None]
        # Routing removes exactly the input it contributes to the short-lived pool.
        z[self.ids,9] -= slow*diverted
        provisional = short+fast*(self.share[self.ids]*diverted-short)
        self.minimum = min(self.minimum,1.+float(z.min()))
        if (free<=0. or self.minimum<=0. or (provisional<0.).any()
                or (self.mode!='no_competition' and self.mass>1.e-9)):
            raise ArithmeticError('Unphysical coupled translation state')
        return z,provisional


def total_protein(z,short,ids,share):
    total = 1.+share*z[:,8]+(1.-share)*z[:,9]
    total[ids] += (1.-share[ids])*short
    return total


def degrees(net,switch,sites,targets,links,length,loading):
    return int(13*len(net.genes)+2*sites.n+sites.m-len(sites.forced)+(links.getnnz(1)>0).sum())


def movement(arrays,forced,threshold):
    moved,distinct = {},{}
    count = 0
    for name,value in arrays.items():
        if name in ('protein','site_abundance'):
            continue
        active = abs(value).max(0)>threshold
        if name=='activity':
            active[forced] = False
        moved[name] = int(active.sum())
        if name in ('translation','young','mature','rna'):
            distinct[name] = int(active.reshape(len(active),-1).any(1).sum())
        count += active.size
    return dict(by_group=moved,genes=distinct,changed=sum(moved.values()),coordinates=count-len(forced))

def integrate(net,switch,sites,targets,links,length,loading,driver,minutes,mode='coupled',subdivide=1):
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
    engine = Transit(length,loading,net.s,ids,mode)
    cache = {}

    def advance(initial,mid,forcing,dt):
        a,h,d,u,x,m,z,short = mid
        a0,h0,d0,u0,x0,m0,z0,y0 = initial
        if dt not in cache:
            cache[dt] = [-np.expm1(-dt*k) for k in (.2,1./60,net.processing,net.r)]
        ar,hr,xr,mr = cache[dt]
        total = total_protein(z,short,ids,engine.share)
        drive = .7*(sites.signal@a+sites.feedback@d)
        if mode!='no_abundance':
            drive += .12*np.log2(total[net.index])
        updated = a0+ar*(np.tanh(drive)-a0)
        updated[sites.forced] = forcing
        dilution = (0. if mode=='no_dilution' else
                    net.s[targets]*(1.+z[targets,7])/total[targets])
        w,e = sites.operations(a,h)
        delta = site_step(d0,w,e,dilution,dt)
        steady,relax = switch.equilibrium(np.exp2(net.drive(a,h)))
        promoter = u0-np.expm1(-dt*relax)*(steady-u0)
        switch.check(promoter)
        initiation = 1.+switch.g*(u-1.)
        diverted = 0. if mode=='no_assembly' else split(1.+z[:,8],partners,ids)[1]
        translated,new = engine.advance(z0,y0,m,diverted,dt)
        return (updated,h0+hr*(a-h0),delta,promoter,x0+xr*(initiation-x0),
                m0+mr*(x-m0),translated,new)

    def observe(state):
        a,h,d,u,x,m,z,short = state
        if np.max(abs(d))>=.5 or np.max(abs(a))>1. or np.max(abs(h))>1.:
            raise ArithmeticError('Unphysical cellular stock')
        protein = np.log2(total_protein(z,short,ids,engine.share))
        site = np.log1p(2*d)/np.log(2.)
        return dict(activity=a,adaptation=h,site=site,site_abundance=site+protein[targets],
                    promoter=np.log2(u),precursor=np.log2(x),rna=np.log2(m),
                    translation=np.log2(1.+z[:,:8]),young=np.log2(1.+z[:,8]),
                    mature=np.log2(1.+z[:,9]),provisional=(1.-engine.share[ids])*short,
                    protein=protein)

    rest = np.ones(n)
    state = (np.zeros(sites.n),np.zeros(sites.n),np.zeros(sites.m),rest,rest,rest,
             np.zeros((n,10)),np.zeros(len(ids)))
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
