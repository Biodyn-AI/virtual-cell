"""An explicit model of kinase and phosphatase flux at canonical phosphorylation sites."""
import numpy as np
from scipy import sparse

BANK = ('balance','no_feedback','driver_only','no_adaptation','two_families','no_erk',
        'no_akt','no_self','no_eraser','strict','unfiltered','compatible','duplicate',
        'low','high','fast','slow','no_prior','rotated','alternate_medium','alternate_reference')


def occupancy(delta,write,erase,p0,tau,dt):
    """Evolve the deviation from p0 with locally fixed inputs. Rest is exactly zero."""
    loss = p0*write+(1-p0)*erase
    equilibrium = p0*(1-p0)*(write-erase)/loss
    return delta-np.expm1(-dt*loss/tau)*(equilibrium-delta)


def normalize(m):
    counts = np.asarray(abs(m).sum(1)).ravel()
    weight = np.divide(1.,counts,out=np.zeros_like(counts,dtype=float),where=counts>0)
    return m.multiply(weight[:,None]).tocsr()


class Circuit:
    def __init__(self,graph,classes,signal,forced,mode):
        if mode not in BANK:
            raise ValueError('Unrecognized site model')
        self.p0 = {'low':.1,'high':.9}.get(mode,.5)
        self.tau = {'fast':.25,'slow':10.}.get(mode,2.)
        self.adapt = 0. if mode=='no_adaptation' else .65
        self.forced = np.asarray(forced)
        self.n = n = len(graph['nodes'])
        self.m = m = len(graph['site_activity'])
        self.target = target = graph['substrate_node']
        self.sign = np.where(graph['site_conflict'],0,graph['site_activity'])
        site = graph['site']
        op = graph['operation']
        source = graph['enzyme_node']
        compatible = classes[mode if mode in ('strict','compatible') else 'kinase_compatible']
        if (signal.shape!=(n,n) or len(set(forced))!=len(forced)
                or np.any((self.forced<0)|(self.forced>=n))
                or not np.isin(self.sign,[-1,0,1]).all() or not np.isin(op,[-1,1]).all()
                or np.any((target< -1)|(target>=n)) or np.any((source< -1)|(source>=n))
                or np.any((site<0)|(site>=m)) or not np.isfinite(signal.data).all()):
            raise ValueError('Graph alignment failed')
        use = source>=0
        if mode!='unfiltered':
            use &= compatible
        if mode=='no_self':
            use &= ~graph['self_edge']
        if mode=='no_eraser':
            use &= op>0
        self.active_sites = np.bincount(site[use],minlength=m)>0
        eligible = self.active_sites&(self.sign!=0)&(target>=0)&~np.isin(target,forced)
        # Each mechanistically represented edge must replace its kinase-to-substrate
        # shortcut. Leave unknown orientations in the conventional graph.
        support = use&eligible[site]
        direct = signal.astype(float).tocoo()
        keep = np.ones(direct.nnz,bool)
        if mode not in ('no_feedback','driver_only','duplicate'):
            removed = target[site[support]]*n+source[support]
            keep = ~np.isin(direct.row*n+direct.col,removed)
        self.removed = int((~keep).sum())
        if mode in ('no_feedback','driver_only'):
            eligible[:] = False
        if mode=='driver_only':
            keep[:] = False
        reduced = sparse.csr_matrix((direct.data[keep],(direct.row[keep],direct.col[keep])),shape=(n,n))
        oriented = sparse.csr_matrix((self.sign[eligible].astype(float),
                         (target[eligible],np.flatnonzero(eligible))),shape=(n,m))
        share = np.where(oriented.getnnz(1)>0,.5,1.)
        self.signal = normalize(reduced).multiply(share[:,None]).tocsr()
        self.feedback = normalize(oriented)*(.5/max(self.p0,1-self.p0))
        enzymes = np.arange(n)
        if mode=='rotated':
            selected = np.unique(source[use])
            enzymes[selected] = np.random.default_rng(659).permutation(selected)
        def aggregate(kind):
            mask = use&(op==kind)
            rows = site[mask]
            counts = np.bincount(rows,minlength=m)
            denom = counts[rows]+int(mode!='no_prior')
            return sparse.csr_matrix((1./denom,(rows,enzymes[source[mask]])),shape=(m,n))
        self.writers,self.erasers = aggregate(1),aggregate(-1)

    def operations(self,a,h):
        change = np.exp2(a-self.adapt*h)-1.
        return 1.+self.writers@change,1.+self.erasers@change

    def advance(self,initial,mid,forcing,dt):
        a,h,d = mid
        w,e = self.operations(a,h)
        activity = np.tanh(.7*(self.signal@a+self.feedback@d))
        updated = initial[0]-np.expm1(-dt/5)*(activity-initial[0])
        updated[self.forced] = forcing
        adaptation = initial[1]-np.expm1(-dt/60)*(a-initial[1])
        return updated,adaptation,occupancy(initial[2],w,e,self.p0,self.tau,dt)


def integrate(net,driver,points,subdivide=1):
    if (driver.shape[1]!=len(net.forced)+1 or not np.isfinite(driver).all()
            or np.any(driver[0]!=0) or not np.all(np.diff(driver[:,0])>0)
            or len(points)<2 or points[0]!=0 or not np.all(np.diff(points)>0)
            or points[-1]>driver[-1,0] or subdivide not in (1,2,4)):
        raise ValueError('Invalid protocol')
    state = np.zeros(net.n),np.zeros(net.n),np.zeros(net.m)
    history = [state]
    boundaries = np.union1d(points,driver[:,0])
    boundaries = boundaries[boundaries<=points[-1]]
    times = np.stack([np.interp(boundaries,driver[:,0],x) for x in driver[:,1:].T],1)
    for i,stop in enumerate(boundaries[1:]):
        start = boundaries[i]
        maxstep = .125 if start<12 else .5 if start<60 else 1. if start<300 else 2.
        steps = int(np.ceil((stop-start)/maxstep))*subdivide
        dt = (stop-start)/steps
        slope = (times[i+1]-times[i])/steps
        for j in range(steps):
            middle = np.tanh(.5*(times[i]+(j+.5)*slope))
            end = np.tanh(.5*(times[i]+(j+1)*slope))
            mid = net.advance(state,state,middle,dt/2)
            state = net.advance(state,mid,end,dt)
        if stop in points:
            history.append(state)
    activity,adapted,delta = (np.stack(block) for block in zip(*history,strict=True))
    occupied = net.p0+delta
    if (len(history)!=len(points) or not ((occupied>0)&(occupied<1)).all()
            or not (abs(activity)<=1).all() or not (abs(adapted)<=1).all()):
        raise ArithmeticError('Unphysical trajectory')
    return dict(response=np.log1p(delta/net.p0)/np.log(2.),activity=activity,
                adaptation=adapted,occupancy=occupied)


def aggregate(net,states):
    values = np.zeros_like(states['response'])
    mask = net.target>=0
    values[:,mask] = net.sign[mask]*states['activity'][:,net.target[mask]]
    return values


def outputs(graph,classes,signal,forced,main,alternate,reference,points,erk,akt,hook=None):
    predictions = {}
    stats = {}
    for mode in BANK:
        if hook is not None:
            hook(mode)
        driver = {'alternate_medium':alternate,'alternate_reference':reference}.get(mode,main)
        allowed = np.ones(len(forced),bool)
        if mode=='two_families':
            allowed = np.isin(forced,np.r_[erk,akt])
        if mode in ('no_erk','no_akt'):
            # Remove the input, allowing any endogenous activity to evolve.
            allowed = ~np.isin(forced,erk if mode=='no_erk' else akt)
        model = Circuit(graph,classes,signal,forced[allowed],mode)
        drive = driver[:,np.r_[True,allowed]]
        state = integrate(model,drive,points)
        predictions[mode] = state['response']
        if mode=='balance':
            original = state
            finer = integrate(model,drive,points,2)
            gap = float(np.max(abs(finer['response']-state['response'])))
            if gap>.001:
                raise ArithmeticError('Trajectory convergence failed '+str(gap))
            stats.update(precision=gap,duplicates_removed=model.removed,active=int(model.active_sites.sum()),
                         regulated=int((model.feedback.getnnz(1)>0).sum()),
                         oriented=int(model.feedback.nnz),imposed=int(len(forced)),
                         writers=int(model.writers.nnz),erasers=int(model.erasers.nnz))
        elif mode=='no_feedback':
            predictions['aggregate'] = aggregate(model,state)
        elif mode=='two_families':
            old = Circuit(graph,classes,signal,forced[allowed],'no_feedback')
            predictions['aggregate_two'] = aggregate(old,integrate(old,drive,points))
    y = predictions['balance']
    predictions['zero'] = np.zeros_like(y)
    predictions['reverse'] = -y
    predictions['mean'] = np.broadcast_to(y.mean(1,keepdims=True),y.shape)
    for scale in (10,25,50,200):
        predictions['scale'+str(scale)] = (scale/100)*y
    for level in (1,3,10):
        for sign,label in [(1,'plus'),(-1,'minus')]:
            values = np.full_like(y,sign*level/100)
            values[0] = 0.
            predictions[label+str(level)] = values
    return predictions,original,stats
