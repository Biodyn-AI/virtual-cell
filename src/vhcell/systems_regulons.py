"""Cross-fitted signed regulatory prior means for an RNA measurement model."""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import softmax

from .systems_instrument import frequencies
from .systems_mixture import basis
from .systems_modules import _edges, _unit_rows
from .systems_noise import assay_noise, interpolate
from .systems_observer import empirical_shape, kinetic_shape

NAMES = tuple('reg_'+s for s in ('linear','base','graph','add','none','direct','unsigned',
                                  'shuffled','common','single','no_anchor','unfiltered','squared','response'))
GRID = np.array([15.,30.,40.,60.,90.,120.,180.,240.,300.])


def groups(n):
    split = np.empty(n,dtype=int)
    split[np.random.default_rng(627).permutation(n)] = np.arange(n)%3
    return split


def networks(evidence,genes,split):
    direct,factors = _edges(evidence.transcription,genes)
    upstream,_ = _edges(evidence.signaling,factors)
    if np.any(direct.getnnz(axis=1)==0):
        raise ValueError('Missing transcriptional annotation')
    def extended(d,u):
        return _unit_rows(sparse.hstack([d,.5*(d@u)],format='csr'))
    full = extended(direct,upstream)
    order = np.arange(len(genes))
    degree = direct.getnnz(axis=1)
    rng = np.random.default_rng(1627)
    for group in range(3):
        for size in np.unique(degree[split==group]):
            rows = np.flatnonzero((split==group)&(degree==size))
            order[rows] = rng.permutation(rows)
    return dict(full=full,direct=direct,unsigned=extended(abs(direct),abs(upstream)),
                shuffled=full[order])


def temporal(half,times):
    norm = np.sqrt((basis(half,GRID)**2).sum(axis=2).mean(axis=1))
    return basis(half,times)/norm[:,None,None]


def _solve(r,h,y,weight,penalty):
    """Apply the three-phase normal equations without a dense gene-by-factor design."""
    gram = np.einsum('nti,ntj,nt->nij',h,h,weight)
    rhs = r.T@np.einsum('nti,nt->ni',h,weight*y)
    diagonal = r.power(2).T@np.diagonal(gram,axis1=1,axis2=2)+penalty[:,None]
    def multiply(vector):
        a = vector.reshape(rhs.shape)
        projected = np.einsum('nij,nj->ni',gram,r@a)
        return (r.T@projected+penalty[:,None]*a).ravel()
    operator = LinearOperator((rhs.size,rhs.size),matvec=multiply,dtype=float)
    precondition = LinearOperator(operator.shape,matvec=lambda v:v/diagonal.ravel(),dtype=float)
    solution,status = cg(operator,rhs.ravel(),M=precondition,rtol=1e-8,atol=1e-10,maxiter=700)
    residual = np.linalg.norm(multiply(solution)-rhs.ravel())/max(1.,np.linalg.norm(rhs))
    if status or not np.isfinite(residual) or residual>1e-6:
        raise ArithmeticError('Unverified activity fit')
    return solution.reshape(rhs.shape)


def activity(graph,h,observed,variance,assay,fit):
    """Fit the regulatory drives only on the activity genes. Apply to all three groups."""
    subset = graph[fit]
    valid = np.isfinite(observed[fit])
    y = np.nan_to_num(observed[fit])
    sigma = np.sqrt(.15**2+variance[fit])
    _,labels,size = np.unique(assay,return_inverse=True,return_counts=True)
    initial = valid*(.15/sigma)**2*5./(len(size)*size[labels])
    weight = initial
    penalty = np.full(graph.shape[1],2.)
    for iteration in range(3):
        drives = _solve(subset,h[fit],y,weight,penalty)
        fitted = np.einsum('nti,ni->nt',h,graph@drives)
        if iteration==0:
            first = fitted
        if iteration<2:
            weight = initial*np.minimum(1.,1.5*sigma/np.maximum(abs(y-fitted[fit]),1e-12))
            penalty = np.maximum(.35,2./np.sqrt(1.+(drives**2).sum(axis=1)/.2**2))
    return first,fitted


def condition(observed,error,assay,kernel,fit):
    """Posterior average of the conditional linear operator, with probabilities held fixed."""
    components = [(0.,0.)]+[(s,r) for s in (.08,.25,.75,2.) for r in (0.,.5,.95)]
    valid = np.isfinite(observed)
    y = np.nan_to_num(observed)
    mask = valid[:,:,None]&valid[:,None,:]
    same = np.equal.outer(assay,assay)
    scores = np.empty((len(y),len(components)))
    operators = np.empty((len(y),len(components),len(assay),len(assay)))
    # Unit blocks for missing coordinates have log determinant zero and zero residual.
    missing = (~valid)[:,None,:]*np.eye(len(assay))
    for j,(scale,share) in enumerate(components):
        covariance = (scale**2*kernel*(share+(1.-share)*same)+error)*mask + missing
        sign,logdet = np.linalg.slogdet(covariance)
        if np.any(sign<=0):
            raise ArithmeticError('Nonpositive covariance')
        precision = np.linalg.inv(covariance)*mask
        scores[:,j] = -.5*(logdet+np.einsum('ni,nij,nj->n',y,precision,y))
        operators[:,j] = (scale**2*share*kernel)@precision
    weights = frequencies(scores[fit & valid.any(axis=1)])
    posterior = softmax(scores+np.log(weights),axis=1)
    return np.einsum('nj,njab->nab',posterior,operators)


def innovation(smoother,z):
    return z-np.einsum('nij,nj->ni',smoother,z)


def coefficients(x,y,squared=False):
    """Bounded smooth absolute regression with a small ridge penalty and no intercept."""
    if not len(y) or not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError('Invalid calibration examples')
    def objective(beta):
        deviation = x@beta-y
        if squared:
            loss = deviation**2
            derivative = 2*deviation
        else:
            loss = np.hypot(.03,deviation)
            derivative = deviation/loss
        return float(loss.mean()+.0005*(beta@beta)), x.T@derivative/len(y)+.001*beta
    fit = minimize(objective,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
                   bounds=[(-2.,2.)]*x.shape[1],options=dict(ftol=1e-14,gtol=1e-9,maxcor=24,maxiter=2000,maxls=80))
    projected = fit.x-np.clip(fit.x-fit.jac,-2.,2.)
    if not fit.success or not np.isfinite(fit.x).all() or np.max(abs(projected))>1.e-5:
        raise ArithmeticError(f'Unverified calibration fit {fit.message} {np.max(abs(projected))}')
    return fit.x


def _centered(values,fit):
    centers = [np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.
               for col in values[fit].T]
    return values-centers


def _linear(program,fit,query):
    curves = np.zeros((len(fit),len(query)))
    count = np.zeros(len(fit))
    for t,y,gain,_ in program:
        curves += interpolate(_centered(y,fit)/gain[:,None],t,query)
        count += np.isfinite(y).any(axis=1)
    return curves/np.where(count>0,count,np.nan)[:,None]


def _source(program,anchor,fit):
    clocks,curves,errors = [],[],[]
    for t,y,gain,technical in program:
        centered = _centered(y,fit)
        # 604 estimates the common extra variance using complete contrasts only.
        error = assay_noise(t,np.where(fit[:,None],centered,np.nan),technical)
        clocks.append(t)
        curves.append(centered/gain[:,None])
        errors.append(error/gain[:,None,None]**2)
    if anchor is not None:
        clocks.append(np.array([120]))
        curves.append(_centered(anchor[:,None],fit)/.6)
        errors.append(np.full((len(fit),1,1),(.16/.6)**2))
    times = np.concatenate(clocks)
    assay = np.repeat(np.arange(len(clocks)),[len(t) for t in clocks])
    covariance = np.zeros((len(fit),len(times),len(times)))
    for i,block in enumerate(errors):
        covariance[np.ix_(np.arange(len(fit)),assay==i,assay==i)] = block
    return times,np.column_stack(curves),covariance,assay


def _interpolator(times,query):
    """Linear map including duplicate assay times, zero at baseline and a final hold."""
    unique,index,count = np.unique(times,return_inverse=True,return_counts=True)
    weights = np.array([np.interp(query,np.r_[0.,unique],np.r_[0.,row]) for row in np.eye(len(unique))])
    return weights[index]/count[index,None]


def _kernel(half,times,y,error,fit):
    kinetic = kinetic_shape(half,times)
    precise = fit & np.isfinite(y).all(axis=1) & (np.diagonal(error,axis1=1,axis2=2)<=.25).all(axis=1)
    empirical = empirical_shape(y[fit],error[fit]) if precise.sum()>=50 else None
    if empirical is None:
        empirical = kinetic
    return .5*kinetic+.4*empirical+.1*np.equal.outer(times,times)


def _correct(base,linear,query,target,calibration,test,z=None,delta=None,squared=False):
    def size(x):
        return abs(x)/(.15+abs(x))
    phase = query/(60.+query)
    gates = (1.,phase,size(base),size(linear-base))
    columns = [signal*gate for signal in (base,linear-base) for gate in gates]
    if z is not None:
        agreement = 2*base*z/(.15**2 + base**2 + z**2)
        columns.extend(delta*gate for gate in (1.,phase,size(base),size(z),agreement))
    features = np.stack(columns,axis=2)
    valid = calibration[:,None]&np.isfinite(target)
    beta = coefficients(features[valid],(target-base)[valid],squared)
    return base[test]+features[test]@beta


def _direction(program,labels,query,half,anchor,graphs,fit,calibration,test):
    target = _linear(labels,calibration,query)
    linear = np.nan_to_num(_linear(program,fit,query))
    output = {'reg_linear':linear[test]}
    for setting in ('full','common','no_anchor'):
        rates = np.full(len(half),240.) if setting=='common' else half
        t,y,error,assay = _source(program,None if setting=='no_anchor' else anchor,fit)
        variance = np.diagonal(error,axis1=1,axis2=2)
        operator = condition(y,error,assay,_kernel(rates,t,y,error,fit),fit)
        interpolation = _interpolator(t,query)
        base = np.einsum('nij,nj->ni',operator,np.nan_to_num(y))@interpolation
        h = temporal(rates,t)
        def learn(z,filtered=True,squared=False):
            delta = innovation(operator,z) if filtered else z
            return _correct(base,linear,query,target,calibration,test,z@interpolation,
                            delta@interpolation,squared)
        first,z = activity(graphs['full'],h,y,variance,assay,fit)
        if setting!='full':
            output['reg_'+setting] = learn(z)
            continue
        output['reg_base'] = base[test]
        output['reg_graph'] = z[test]@interpolation
        output['reg_add'] = base[test]+innovation(operator,z)[test]@interpolation
        output['reg_none'] = _correct(base,linear,query,target,calibration,test)
        output['reg_single'] = learn(first)
        output['reg_unfiltered'] = learn(z,filtered=False)
        output['reg_squared'] = learn(z,squared=True)
        output['reg_response'] = learn(z)
        for variant in ('direct','unsigned','shuffled'):
            _,alternative = activity(graphs[variant],h,y,variance,assay,fit)
            output['reg_'+variant] = learn(alternative)
    return output


def predict(programs,genes,query,half,anchor,evidence):
    """Only two supplied program lists of (clock, response, gain, technical variance)."""
    n = len(genes)
    if (len(programs)!=2 or not all(programs) or len(set(genes))!=n or half.shape!=(n,)
            or np.any(half<=0) or not np.isfinite(half).all() or anchor.shape!=(n,)
            or np.isinf(anchor).any() or not np.isfinite(query).all() or np.any(query<=0)):
        raise ValueError('Invalid input panel')
    for program in programs:
        for t,y,gain,_ in program:
            if (not len(t) or min(t)<=0 or (np.diff(t)<=0).any() or not np.isfinite(t).all()
                    or y.shape!=(n,len(t)) or np.isinf(y).any() or gain.shape!=(n,)
                    or not np.isfinite(gain).all() or np.any(gain<=0)):
                raise ValueError('Invalid source assay')
    split = groups(n)
    graphs = networks(evidence,genes,split)
    estimates = {name:np.zeros((n,len(query))) for name in NAMES}
    for group in range(3):
        test = split==group
        calibration,fit = split==(group+1)%3,split==(group+2)%3
        for direction in (0,1):
            values = _direction(programs[direction],programs[1-direction],query,half,anchor,
                                graphs,fit,calibration,test)
            if set(values)!=set(NAMES):
                raise ArithmeticError('Missing controls')
            for name in NAMES:
                estimates[name][test] += .5*values[name]
    if any(not np.isfinite(v).all() for v in estimates.values()):
        raise ArithmeticError('Incomplete prediction')
    return estimates
