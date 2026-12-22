"""Direct EGF response with finite translation resources across coding genes."""
import numpy as np
from scipy import sparse
from scipy.stats import rankdata

from .systems_cell import INPUTS

MODES = ('full','unlimited','equal','old','common_q','no_feedback','no_adaptation',
         'no_peers','shuffled','pathway','reaction','no_erk','no_akt','uniform','zero')


def occupancy(basal):
    """Use a rank proxy only for genes with positive RNA and footprint measurements."""
    supported = np.isfinite(basal[:,:2]).all(1)&(basal[:,:2]>0).all(1)
    q = np.full(len(basal),.45)
    if supported.any():
        ratio = basal[supported,1]/basal[supported,0]
        q[supported] = .3+.3*(rankdata(ratio)-.5)/len(ratio)
    return q


def normalized(matrix):
    absolute = np.asarray(abs(matrix).sum(axis=1)).ravel()
    return matrix.multiply(np.divide(1.,absolute,out=np.zeros_like(absolute,dtype=float),
                                    where=absolute>0)[:,None]).tocsr()


def peer_operators(direct,pathway,reaction,mode):
    """Map only direct senders into unsigned recipients without forming a gene clique."""
    groups = []
    if mode not in ('no_peers','reaction'):
        groups.append(pathway)
    if mode not in ('no_peers','pathway'):
        groups.append(reaction)
    support = np.zeros(len(direct))
    operators = []
    for group in groups:
        size = group.getnnz(0)
        if np.any((size<2)|(size>300)) or not np.all(group.data==1):
            raise ValueError('Only selected 2–300-member annotations may enter')
        source = group[direct].T.tocsr()
        recipient = group.multiply((1./(size-1))[None,:]).tocsr()
        weight = recipient@source.getnnz(1)
        eligible = (~direct)&(weight>0)
        support += eligible
        divisor = np.divide(1.,weight,out=np.zeros(len(direct)),where=eligible)
        operators.append((recipient.multiply(divisor[:,None]).tocsr(),source))
    return operators,support


class Circuit:
    def __init__(self,meta,signal,transcription,pathways,reactions,mode='full'):
        self.mode = mode
        self.genes = genes = np.asarray(meta['genes'])
        n = len(genes)
        if (mode not in MODES or len(set(genes))!=n or signal.shape!=(n,n)
                or transcription.shape!=(n,n) or not np.isfinite(signal.data).all()
                or not np.isfinite(transcription.data).all()):
            raise ValueError('Invalid variant or network')
        active = (signal.getnnz(0)+signal.getnnz(1)+transcription.getnnz(0)>0)|np.isin(genes,INPUTS)
        self.index = np.flatnonzero(active)
        self.nodes = genes[active]
        positions = dict(zip(self.nodes,range(len(self.nodes))))
        self.clamps = np.array([positions[k] for k in INPUTS])
        self.signal = normalized(signal[active][:,active])
        self.direct = transcription.getnnz(1)>0
        np.testing.assert_array_equal(self.direct,meta['modeled'])
        self.transcription = normalized(transcription[self.direct][:,active])
        self.peers,self.support = peer_operators(self.direct,pathways,reactions,mode)

        def clock(key,default):
            v = np.where(np.isnan(meta[key])|(mode=='uniform'),default,meta[key])
            if v.shape!=(n,) or not np.isfinite(v).all() or np.any(v<=0.):
                raise ValueError('Nonpositive time constant')
            return v
        self.processing = 1./clock('delay_min',10.)
        self.r = np.log(2.)/clock('rna_half_min',240.)
        self.s = np.log(2.)/clock('protein_half_min',1440.)
        self.q = occupancy(meta['basal']) if mode!='common_q' else np.full(n,.45)
        weights = np.where(np.isnan(meta['demand']),0.,meta['demand'])
        if mode=='old':
            weights = weights*self.direct
        if mode=='equal':
            weights = np.ones(n)
        if (not np.isfinite(weights).all() or np.any(weights<0.) or not weights.sum()>0.):
            raise ValueError('Invalid resource weights')
        self.w = weights/weights.sum()
        self.cost = .75*self.w/self.q
        self.off = .2+self.r
        self.on = self.off*self.q/(1.-self.q)/.25

    def drive(self,activity,adapted):
        factors = activity if self.mode=='no_adaptation' else activity-.65*adapted
        direct = 1.5*np.tanh(self.transcription@factors)
        z = np.zeros(len(self.genes))
        for receiver,sender in self.peers:
            z += receiver@(sender@direct)
        z *= .3/np.maximum(1.,self.support)
        z[self.direct] = direct
        return z

    def check(self,m,b):
        free = .25 if self.mode=='unlimited' else 1.-self.cost@b
        if (not 0<=free<=1 or not np.isfinite(m).all() or not np.isfinite(b).all()
                or np.min(b)<0 or np.min(m-b)<-1e-11):
            raise ArithmeticError('Free resource or unengaged message outside its physical range')
        return free


def simulate(net,minutes,driver,max_step=1.):
    """Exponentially relax each stock to a midpoint-dependent target and rate."""
    times = np.asarray(minutes,float)
    driver = np.array(driver,float,copy=True)
    if (len(times)<2 or times[0]!=0 or np.any(np.diff(times)<=0)
            or not np.isfinite(times).all() or not 0<max_step<=1
            or driver.ndim!=2 or driver.shape[1]!=3 or driver[0,0]!=0
            or not np.isfinite(driver).all() or driver[-1,0]<times[-1]
            or np.any(np.diff(driver[:,0])<=0)):
        raise ValueError('Invalid signal or output times')
    if net.mode in ('zero','no_erk'):
        driver[:,1] = 0.
    if net.mode in ('zero','no_akt'):
        driver[:,2] = 0.

    def boundary(t):
        values = [np.interp(t,driver[:,0],signal) for signal in driver[:,1:].T]
        return np.repeat(np.tanh(.5*np.asarray(values)),2)

    rates = {}
    def advance(initial,mid,dt,end):
        a,h,p,m,b,v = mid
        if dt not in rates:
            rates[dt] = [-np.expm1(-dt*k) for k in (.2,1./60,net.processing,net.r,net.s)]
        ar,hr,pr,mr,vr = rates[dt]
        drive = .7*(net.signal@a)
        if net.mode!='no_feedback':
            drive += .12*np.log2(v[net.index])
        activity = initial[0]+ar*(np.tanh(drive)-initial[0])
        activity[net.clamps] = boundary(end)
        target = np.exp2(net.drive(a,h))
        binding = net.on*net.check(m,b)
        rate = binding+net.off
        engaged = initial[4]-np.expm1(-dt*rate)*(binding*m/rate-initial[4])
        return (activity,initial[1]+hr*(a-initial[1]),initial[2]+pr*(target-initial[2]),
                initial[3]+mr*(p-initial[3]),engaged,initial[5]+vr*(b/net.q-initial[5]))

    a = np.zeros(len(net.nodes))
    a[net.clamps] = boundary(0.)
    one = np.ones(len(net.genes))
    state = a,np.zeros_like(a),one,one,net.q,one
    keys = ('activity','adaptation','precursor','rna','engaged','protein','free')
    output = {k:[] for k in keys}
    t = 0.
    for stop in np.union1d(times,driver[driver[:,0]<=times[-1],0]):
        while t<stop:
            end = min(t+max_step,stop)
            mid = advance(state,state,(end-t)/2,(t+end)/2)
            state = advance(state,mid,end-t,end)
            t = end
        if stop in times:
            a,h,p,m,b,v = state
            free = net.check(m,b)
            for k,x in zip(keys,(a,h,np.log2(p),np.log2(m),np.log2(b/net.q),np.log2(v),free),strict=True):
                output[k].append(x)
    stacked = {k:np.stack(v) for k,v in output.items()}
    if not all(np.isfinite(v).all() for v in stacked.values()):
        raise ArithmeticError('Nonfinite trajectories')
    return stacked
