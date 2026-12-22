"""Infer a sustained transcriptional response shared through biological annotations."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import logsumexp

MODES = ('setpoint','no_shared','tf_only','groups_only','shuffle_network','no_durable',
         'no_transient','no_simulation','no_external','rise20','rise180','decay_6h','decay_day',
         'no_histone','histone_only','no_assembly','plateau')


def response(clock,mode):
    if mode=='no_durable':
        return np.zeros_like(clock)
    onset = {'rise20':20.,'rise180':180.}.get(mode,60.)
    curve = -np.expm1(-clock/onset)
    if mode in ('decay_6h','decay_day'):
        half = 360 if mode=='decay_6h' else 1440
        curve *= np.exp2(-np.maximum(clock-240.,0.)/half)
    return curve


def design(matrices,mode):
    """Normalize each annotation family separately, preserving regulator signs."""
    blocks = []
    n = matrices[0].shape[0]
    if mode in ('no_shared','no_durable','plateau'):
        return sparse.csr_matrix((n,0))
    stratum = np.zeros(n,int)
    for i,(block,scale) in enumerate(zip(matrices,(.12,.08,.06),strict=True)):
        if (mode=='tf_only' and i) or (mode=='groups_only' and not i):
            continue
        block = block.astype(float).tocsr()
        block.eliminate_zeros()
        block = block[:,block.getnnz(0)>0]
        norm = np.sqrt(block.multiply(block).sum(1).A.ravel())
        stratum += (norm>0)*(2**i)
        weight = np.divide(scale,norm,out=np.zeros(n),where=norm>0)
        blocks.append(block.multiply(weight[:,None]))
    x = sparse.hstack(blocks,format='csr')
    if mode=='shuffle_network':
        rng = np.random.default_rng(697)
        order = np.arange(n)
        for group in np.unique(stratum):
            indices = np.flatnonzero(stratum==group)
            order[indices] = rng.permutation(indices)
        x = x[order]
    return x


def ridge(x,weight,linear):
    """Solve (I + Xᵀ W X)β = Xᵀ linear without a dense gene covariance."""
    p = x.shape[1]
    rhs = x.T@linear
    if not rhs.any():
        return np.zeros(p),0.
    diagonal = 1.+x.multiply(x).T@weight
    system = LinearOperator((p,p),matvec=lambda b:b+x.T@(weight*(x@b)),dtype=float)
    scale = LinearOperator((p,p),matvec=lambda b:b/diagonal,dtype=float)
    beta,status = cg(system,rhs,M=scale,rtol=1.e-10,atol=0.)
    error = float(np.linalg.norm(system@beta-rhs)/np.linalg.norm(rhs))
    if status or not error<1.e-7:
        raise ArithmeticError('Unresolved network normal equations')
    return beta,error


def factors(mean,kernel,op,y,noise,step,mode):
    """Compress observation likelihoods to quadratics in each shared log rate."""
    mask = np.isfinite(y)
    h = op*mask[:,:,None]
    r = noise*mask[:,:,None]*mask[:,None,:]+np.eye(y.shape[1])*(~mask)[:,:,None]
    # The two right hand sides are the observations minus their prior means,
    # and the response to a unit sustained drive at the measurement windows.
    residual = np.where(mask,y,0.)-(h@mean[:,:,None])[:,:,0]
    rhs = np.stack([residual,h@step],axis=2)
    cross = kernel@h.transpose(0,2,1)
    raw = h@cross
    stats,updates = [],[]
    for scale,prior in ((.12,.9),(.8,.1)):
        variance = 0. if mode=='no_transient' else scale**2
        v = r+variance*raw
        sign,logdet = np.linalg.slogdet(v)
        if not (sign==1).all():
            raise ArithmeticError('Nonpositive evidence covariance')
        dual = np.linalg.solve(v,rhs)
        gram = rhs.transpose(0,2,1)@dual
        score,precision = gram[:,0,1],gram[:,1,1]
        base = np.log(prior)-.5*(logdet+gram[:,0,0])
        updates.append(variance*(cross@dual))
        # Rank-one integration of the independent, local part of the durable drive.
        for sigma,p in ((.08,.85),(.45,.15)):
            d = sigma**2
            den = 1.+d*precision
            offset = base+np.log(p)-.5*(np.log(den)-d*score**2/den)
            stats.append((offset,score/den,precision/den,d*score/den,1./den))
    return np.array(stats).transpose(1,2,0),updates


def fit(mean,kernel,op,y,noise,x,step,mode):
    if (mode not in MODES or not np.isfinite(mean).all() or mean[:,0].any()
            or np.isinf(y).any() or not np.isfinite(step).all() or step[0]!=0.):
        raise ValueError('Invalid response model')
    (offset,linear,weight,local,slope),updates = factors(mean,kernel,op,y,noise,step,mode)
    beta = np.zeros(x.shape[1])
    objectives,errors,changes = [],[],[]
    for iteration in range(16):
        shared = (x@beta)[:,None]
        raw = offset+shared*(linear-.5*weight*shared)
        norm = logsumexp(raw,axis=1,keepdims=True)
        prob = np.exp(raw-norm)
        objectives.append(norm.sum()-.5*(beta@beta))
        if iteration==15:
            break
        new,error = ridge(x,(prob*weight).sum(1),(prob*linear).sum(1))
        changes.append(float(np.linalg.norm(new-beta)))
        beta = new
        errors.append(error)
    if min(np.diff(objectives)) < -1.e-7 or not np.isfinite(objectives).all():
        raise ArithmeticError('Penalized objective failed')
    np.testing.assert_allclose(prob.sum(1),1.,atol=2.e-12,rtol=0.)
    amplitude = local+slope*shared
    durable = (amplitude*prob).sum(1)
    transient = np.zeros_like(mean)
    for j in range(4):
        correction = updates[j//2]
        transient += prob[:,j,None]*(correction[:,:,0]-amplitude[:,j,None]*correction[:,:,1])
    starts = mean+transient+durable[:,None]*step
    return dict(starts=starts,probability=prob,beta=beta,shared=shared[:,0],amplitude=durable,
                transient=transient,objective=np.asarray(objectives),residual=np.asarray(errors),
                change=np.asarray(changes))
