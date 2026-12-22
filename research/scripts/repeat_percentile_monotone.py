"""Study 341. Calibrate cell-pair ordering probabilities in the receiving bank."""
import numpy as np
from scipy.optimize import isotonic_regression,lsq_linear
from scripts.repeat_percentile_deploy import estimate
from scripts.repeat_percentile_projection import project

ARMS=['monotone_global','monotone_context','monotone_depth','monotone_relative',
      'monotone_shuffled','monotone_fit']
CONTEXTS=['depth','CD3','CD25','CD27','CD45RO','CD127','CD279']
DIRECTIONS=['global',*CONTEXTS,*['shuffled_'+k for k in CONTEXTS]]
K=32
BINS=2*K+1


def contexts(x,q):
    visible=np.vstack((x,q)).astype(float)
    total=visible.sum(1)
    contrast=np.log1p(visible)-np.log1p((total[:,None]-visible)/5.)
    profile=np.column_stack([total,contrast])
    flags=(profile>np.median(profile,axis=0)).astype(int)
    return flags[:len(x)],flags[len(x):]


def grid(score):
    """Treat the two interpolation masses as probabilities on adjacent knots."""
    z=np.clip(.5+(score-.5)*len(score)/(len(score)-1),0.,1.)*K
    lo=np.minimum(z.astype(int),K-1)
    return lo,z-lo


def pair_counts(score,truth,flag):
    """One block, one marker. The four endpoint products occupy three differences."""
    n=len(score)
    a,t=grid(score)
    i,j=np.where(~np.eye(n,dtype=bool))
    delta=a[i]-a[j]+K
    wins=(truth[i]>truth[j])+.5*(truth[i]==truth[j])
    groups=flag.shape[1]
    code=(4*np.arange(groups)[:,None]+2*flag[i].T+flag[j].T)*BINS
    location=code+delta
    entries=groups*4*BINS
    out=np.zeros((2,entries))
    for shift,mass in [(-1,(1-t[i])*t[j]),(0,t[i]*t[j]+(1-t[i])*(1-t[j])),(1,t[i]*(1-t[j]))]:
        ids=(location+shift).ravel()
        for row,w in enumerate((mass,mass*wins)):
            out[row]+=np.bincount(ids,weights=np.tile(w,groups),minlength=entries)
    return out.reshape(2,groups,2,2,BINS)/(n-1)


def isotonic(mass,wins,prior,strength):
    weights=mass+strength
    return isotonic_regression((wins+strength*prior)/weights,weights=weights).x


def curves(raw):
    """Shrink each conditional probability to the laboratory's unconditional curve."""
    mass,wins=raw
    total=raw[:,0].sum((1,2))
    center=isotonic(*total,np.clip(.5+np.arange(-K,K+1)/K,0,1),1.)
    center=.5*(center+1-center[::-1])
    maps=np.empty((len(mass)+1,2,2,BINS))
    maps[0]=center
    for group,i,j in np.ndindex(mass.shape[:3]):
        maps[group+1,i,j]=isotonic(mass[group,i,j],wins[group,i,j],center,4.)
    # An ordered pair and its reversal must have complementary probabilities.
    reverse=1-maps.transpose(0,2,1,3)[:,:,:,::-1]
    np.testing.assert_allclose(maps,reverse,atol=2.e-12,rtol=0.)
    return .5*(maps+reverse)


def bank(packets,*,shuffle=False):
    """Use only the paired cells and visible context flags for each calibration curve."""
    rng=np.random.default_rng(34101)
    count=14 if shuffle else 7
    evidence=np.zeros((6,2,count,2,2,BINS))
    flags=[]
    for packet in packets:
        ref,query=contexts(packet['x'],packet['query'])
        flags.append(query)
        s=packet['held'].mean(0)
        for start in range(0,128,32):
            rows=slice(start,start+32)
            c=ref[rows]
            if shuffle:
                c=np.column_stack([c,rng.permutation(c)])
            for j in range(6):
                evidence[j]+=pair_counts(s[rows,j],packet['y'][rows,j],c)
    np.testing.assert_allclose(evidence[:,0].sum((2,3,4)),len(packets)*128,rtol=1.e-12)
    return np.stack([curves(y) for y in evidence]),flags


def expectation(score,context,maps):
    """Sum over opponent histograms exactly, retaining all self comparisons."""
    a,t=grid(score)
    flags=np.column_stack([np.zeros(len(score),int),context])
    if maps.shape!=(flags.shape[1],2,2,BINS):
        raise ValueError('Expected one unconditional map and one per context')
    # For own bin a, sum_b histogram[b] times T[a-b+K].
    out=np.empty_like(flags,dtype=float)
    for k,c in enumerate(flags.T):
        hist=(np.bincount(c*(K+1)+a,weights=1-t,minlength=2*(K+1))+
              np.bincount(c*(K+1)+a+1,weights=t,minlength=2*(K+1))).reshape(2,K+1)
        table=np.array([np.convolve(maps[k,i,0],hist[0],'valid')+
                        np.convolve(maps[k,i,1],hist[1],'valid') for i in range(2)])
        out[:,k]=(1-t)*table[c,a]+t*table[c,a+1]
    return out/len(score)


def directions(base,flags,maps):
    storage=np.empty((*base.shape,maps.shape[1]))
    if maps.shape[1]==15:
        flags=np.column_stack([flags,flags])
    for j in range(6):
        est=expectation(base[:,j],flags,maps[j])
        storage[:,j,0]=est[:,0]-base[:,j]
        storage[:,j,1:]=est[:,1:]-est[:,[0]]
    np.testing.assert_allclose(storage.mean(0),0.,atol=2.e-12,rtol=0.)
    return storage


def products(base,d,truth):
    residual=np.dstack((base-truth,d)).reshape(-1,d.shape[-1]+1)
    return residual.T@residual/len(residual)


def fit(gram):
    """Bounded, standardized ridge fit with the 336 estimate at zero change."""
    if gram.shape!=(16,16) or not np.isfinite(gram).all():
        raise ValueError('Require a finite Gram matrix for the base and 15 directions')
    coefficients=np.zeros((6,15))
    fields=([0],range(1,8),[0,1],[0,*range(2,8)],[0,*range(8,15)],range(8))
    for i,selected in enumerate(fields):
        index=np.array(selected)+1
        H=gram[np.ix_(index,index)]
        y=-gram[index,0]
        matrix=H+.25*np.diag(H.diagonal().clip(1.e-8))
        # Normalize the full objective for a useful tolerance even on tiny MSEs.
        scale=np.max(np.diag(matrix))
        lower=np.linalg.cholesky(matrix/scale)
        sol=lsq_linear(lower.T,np.linalg.solve(lower,y/scale),bounds=(0.,.5),
                       method='bvls',tol=1.e-13)
        if not sol.success:
            raise ValueError(sol.message)
        theta=np.clip(sol.x,0.,.5)
        update=np.clip(theta-(matrix@theta-y)/scale,0.,.5)
        np.testing.assert_allclose(update,theta,rtol=0.,atol=1.e-10)
        coefficients[i,selected]=theta
    return coefficients


def correct(base,changes,theta):
    return project(base+changes@theta)


def predict(packets,weights,theta):
    """One lab using the study 323 packet schema. The reference bank is rebuilt locally."""
    if theta.shape!=(8,) or not (theta.min()>=0 and theta.max()<=.5):
        raise ValueError('Require eight finite calibration strengths between zero and one half')
    forecasts=estimate(packets,weights)
    maps,flags=bank(packets)
    return [correct(p,directions(p,c,maps),theta) for p,c in zip(forecasts,flags,strict=True)]
