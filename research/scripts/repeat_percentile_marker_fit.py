"""Partial pooling by marker and corrections for tied measurement levels, study 339."""
import numpy as np
from scipy.optimize import isotonic_regression
from scripts.repeat_percentile_cell_weights import BASE,components,local_stats
from scripts.repeat_percentile_deploy import _validate
from scripts.repeat_percentile_feedback import feedback
from scripts.repeat_percentile_projection import project
from scripts.repeat_percentile_score import percentile

ARMS=['marker_shared','marker_separate','marker_linear','marker_rotated','marker_ties','marker_fit']
DIRECTIONS=['spread','level','local','own','peers','slope','bend','envelope']
BLOCKS=[slice(71,115),slice(115,181),slice(181,None,2),slice(182,None,2)]


def moments(values,n):
    """First two shifted Legendre coefficients and bin means of the reference tie map."""
    counts=np.unique(values,return_counts=True)[1]
    mass=counts/len(values)
    edges=np.r_[0.,mass.cumsum()]
    mid=.5*(edges[1:]+edges[:-1])
    slope_change=-np.sum(mass**3)
    antiderivative=2*edges**3-3*edges**2+edges
    bend=5*np.dot(mid,np.diff(antiderivative))
    integral=np.r_[0.,(mass*mid).cumsum()]
    averages=n*np.diff(np.interp(np.arange(n+1)/n,edges,integral))
    return slope_change,bend,averages


def envelope(p,grid):
    order=np.argsort(p,kind='stable')
    out=np.empty_like(p)
    out[order]=p[order]-isotonic_regression(p[order]-grid).x
    return out


def directions(design,w,y,*,rotation=True):
    """Return projected base and centered features. Rotation is used by a control only."""
    p=project((design@w).clip(0,1))
    first=[p-.5]+[design[:,:,block]@w[block] for block in BLOCKS]
    shapes=[moments(y[:,j],len(p)) for j in range(6)]
    maps=[]
    for offset in range(2 if rotation else 1):
        transfer=np.empty((*p.shape,3))
        for j,q in enumerate(p.T):
            slope,bend,grid=shapes[j-offset]
            transfer[:,j,0]=slope*(q-.5)
            transfer[:,j,1]=bend*(6*q*q-6*q+1)
            transfer[:,j,2]=envelope(q,grid)-q
        maps.append(transfer)
    features=np.dstack(first+maps)
    return p,features-features.mean(0)


def products(p,d,truth):
    residual=np.dstack((p-truth,d)).transpose(1,0,2)
    return residual.transpose(0,2,1)@residual/len(p)


def fit(gram):
    """Normal equations for the common vector and six deviations; fit all ablations."""
    if gram.shape!=(6,12,12) or not np.isfinite(gram).all():
        raise ValueError('Require six finite Gram matrices with 11 directions and a residual')
    weights=np.zeros((6,6,11))
    main=list(range(8))
    groups=[main,main,list(range(5)),[0,1,2,3,4,8,9,10],[5,6,7],main]
    for k,fields in enumerate(groups):
        # Column zero holds base minus truth, so the RHS carries a minus sign.
        slots=np.array(fields)+1
        H=gram[:,slots][:,:,slots]
        target=-gram[:,slots,0]
        D=np.diag(H.mean(0).diagonal().clip(1.e-8))
        r=len(fields)
        # Work with the sum of the six objectives. The shared penalty is 6/4.
        matrix=np.zeros((7*r,7*r))
        rhs=np.r_[target.sum(0),target.ravel()]
        matrix[:r,:r]=H.sum(0)+1.5*D
        for j in range(6):
            block=slice((j+1)*r,(j+2)*r)
            matrix[:r,block]=matrix[block,:r]=H[j]
            matrix[block,block]=H[j]+D
        keep=slice(0,r) if k==0 else slice(r,None) if k==1 else slice(None)
        solution=np.zeros(7*r)
        solution[keep]=np.linalg.solve(matrix[keep,keep],rhs[keep])
        weights[k][:,fields]=solution[:r]+solution[r:].reshape(6,r)
    return weights


def correct(p,d,theta):
    return project(p+np.sum(d*theta,axis=2))


def predict(packets,weights,theta):
    """One historical-format bank per receiving lab. No query outcomes are accepted."""
    if (len(packets)<2 or weights.shape!=(193,) or not np.isfinite(weights).all()
            or abs(weights[:71].sum()-1.)>1.e-9 or theta.shape!=(6,8) or not np.isfinite(theta).all()):
        raise ValueError('Expected normalized 193-vector, six by eight adjustment and a bank')
    observed,queries,rotations=[],[],[]
    for packet in packets:
        _validate(packet)
        p=packet['forecasts']
        observed.append(packet['x'])
        queries.append((packet['query'],p[BASE.index('context96')],p[BASE.index('cross_matched')]))
        control,matched=packet['held']
        truth=np.vstack([percentile(block) for block in np.split(packet['y'],4)])
        rotations.append(np.stack([control,control,matched,truth]))
    changes=feedback(np.stack(observed),np.stack(rotations),queries)
    forecasts=[]
    for packet,extra in zip(packets,changes,strict=True):
        stats=local_stats(packet['x'],packet['y'],packet['query'])
        design=np.dstack((components(packet['forecasts'],BASE,stats),extra))
        base,d=directions(design,weights,packet['y'],rotation=False)
        forecasts.append(correct(base,d,theta))
    return forecasts
