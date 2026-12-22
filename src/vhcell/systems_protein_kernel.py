"""Cross-program protein calibration with transcriptome and biological covariance."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

MODES = ('hierarchical','prior','reliability_mean','transit_mean','no_transit',
         'no_graph','no_matching','no_local','no_sequence','constant_context',
         'gaussian','weak','strong','shuffle_graph','shuffle_matching')


@dataclass(frozen=True)
class GeneView:
    rna: np.ndarray
    valid: np.ndarray
    forecast: dict
    quality: float
    mask: np.ndarray | None = None
    y: np.ndarray | None = None


@dataclass(frozen=True)
class Design:
    shared: list
    context: list
    biology: list
    similarity: np.ndarray
    positions: list


def similarity(signals,quality):
    """Positive semidefinite even when two responses have opposite directions."""
    scale = np.linalg.norm(signals,axis=1,keepdims=True)
    u = signals/np.maximum(scale,1.e-12)
    return .30+.45*(u@u.T)+.25*np.cos(np.pi*(quality[:,None]-quality[None,:]))


def covariance(d):
    """Return products against training and receiving genes, never dense gene kernels."""
    selected = [[block[i][idx] for i,idx in enumerate(d.positions)]
                for block in (d.shared,d.context,d.biology)]
    shared,context,biology = selected
    piv = len(d.positions[0])
    diag = []
    for i in range(2):
        diagonal = np.sum(context[i]**2,axis=1)+biology[i].multiply(biology[i]).sum(1).A.ravel()
        diag.append(np.sum(shared[i]**2,axis=1)+d.similarity[i,i]*diagonal)

    def products(v,sites):
        left,right = v[:piv],v[piv:]
        c = shared[0].T@left+shared[1].T@right
        context_a,context_b = context[0].T@left,context[1].T@right
        spatial_a,spatial_b = biology[0].T@left,biology[1].T@right
        parts = []
        for i in sites:
            a,b = d.similarity[i,:2]
            parts.append(shared[i]@c+context[i]@(a*context_a+b*context_b)
                         +biology[i]@(a*spatial_a+b*spatial_b))
        return np.concatenate(parts)

    return lambda v:products(v,(0,1)),np.concatenate(diag),lambda v:products(v,(2,))


def estimate(design,signal,sigma,steps=6):
    kernel,diagonal,apply = covariance(design)
    n = len(signal)
    if n!=len(sigma) or n!=len(diagonal) or np.any(sigma<=0.) or steps<1:
        raise ValueError('Invalid conditioning inputs')
    w = np.ones(n)
    trace = []
    beta = None
    for _ in range(steps):
        variance = sigma**2/w
        op = LinearOperator((n,n),matvec=lambda b:kernel(b)+variance*b,dtype=float)
        pre = LinearOperator((n,n),matvec=lambda b:b/(variance+diagonal),dtype=float)
        beta,code = cg(op,signal,M=pre,x0=beta,rtol=1.e-10,atol=0.)
        prediction = kernel(beta)
        error = np.linalg.norm(signal-prediction-variance*beta)/max(1.e-14,np.linalg.norm(signal))
        if code or not error<1.e-6:
            raise ArithmeticError('Unresolved conditional covariance')
        trace.append(float(error))
        w = 1./np.sqrt(1.+((signal-prediction)/(.6*sigma))**2)
    return apply(beta),trace


def departures(view,annotation,mode):
    """Prior scales are in log2 protein units per unit coefficient."""
    p = view.forecast
    rna = np.where(view.valid,view.rna-np.median(view.rna[view.valid]),0.)
    z = np.tanh(rna/.5)
    base = p['reliability']
    transit = p['transit'] if mode!='no_transit' else base
    center = .5*(base+transit)
    mean = {'reliability_mean':base,'transit_mean':transit}.get(mode,center)
    terms = [np.full(len(z),.016),.06*rna,.030*z,.35*base,.40*(transit-base),
             .22*(p['responsive']-p['conservative'])]
    for label in ('strong_prior','uncorrected','mean_only','daily_clock','no_shared','assembly','asm_free'):
        terms.append(.22*(p[label]-base))
    if mode!='no_transit':
        for label in ('no_age','no_competition','no_crowding','recent','constant_protein'):
            terms.append(.25*(p[label]-transit))
    context = np.column_stack(terms)
    # Similar programs can share more calibration. The population terms remain
    # available even when the new program has an orthogonal RNA response.
    shared = [.65*context,.35*(view.quality-.5)*context]
    if mode!='no_sequence':
        shared.extend([.0035*annotation,.010*z[:,None]*annotation,
                       .06*center[:,None]*annotation])
    return mean,np.column_stack(shared),.85*context,z


def permute(chrom,seed):
    rng = np.random.default_rng(seed)
    order = np.arange(len(chrom))
    for label in np.unique(chrom):
        pos = np.flatnonzero(chrom==label)
        order[pos] = rng.permutation(pos)
    return order


def fit(views,annotation,graph,chrom,mode):
    if (mode not in MODES or len(views)!=3 or views[-1].y is not None
            or views[-1].mask is not None or any(v.mask is None or v.y is None for v in views[:2])):
        raise ValueError('Two training programs and an unlabeled target required')
    n = len(chrom)
    means,shared,context,signals = map(list,zip(*(departures(view,annotation,mode) for view in views)))
    target = views[-1]
    if mode=='prior':
        return np.where(target.valid,means[2],0.),[]
    position = [np.flatnonzero(v.mask) for v in views[:2]]+[np.flatnonzero(target.valid)]
    if not all(len(i) for i in position):
        raise ValueError('Empty training or test group')
    sim = similarity(np.stack(signals),np.array([v.quality for v in views]))
    if mode=='constant_context':
        sim = np.ones_like(sim)

    identity = sparse.eye(n,format='csr')
    if mode=='shuffle_graph':
        graph = graph[permute(chrom,714)]
    # Only the receiving row assignment changes in the matching control.
    scale = {'weak':.5,'strong':2.}.get(mode,1.)
    biology = []
    for i,z in enumerate(signals):
        factors = []
        if mode not in ('no_graph','no_local'):
            factors.append(.014*graph)
        if mode not in ('no_matching','no_local'):
            match = identity[permute(chrom,1714)] if mode=='shuffle_matching' and i==2 else identity
            factors.append(.030*match)
        matrix = sparse.hstack(factors,format='csr') if factors else sparse.csr_matrix((n,0))
        biology.append(scale*sparse.hstack([matrix,matrix.multiply(1.5*z[:,None])],format='csr'))
    residuals,sigmas = [],[]
    for i,v in enumerate(views[:2]):
        valid = v.mask
        if valid.dtype!=bool or (valid&~v.valid).any():
            raise ValueError('Ineligible training observations')
        r = v.y[valid]-means[i][valid]
        if not np.isfinite(r).all():
            raise ValueError('Nonfinite training measurements')
        mad = np.median(np.abs(r-np.median(r)))/.67449
        residuals.append(r)
        sigmas.append(np.full(len(r),np.clip(mad,.04,.5)))
    design = Design(shared,context,biology,sim,position)
    addon,trace = estimate(design,np.concatenate(residuals),np.concatenate(sigmas),
                           1 if mode=='gaussian' else 6)
    output = np.zeros(n)
    output[target.valid] = means[2][target.valid]+addon
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite protein predictions')
    return output,trace
