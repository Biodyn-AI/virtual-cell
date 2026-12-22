"""Study 764. Sparse calibration of a fixed donor library, without any assay I/O."""
import numpy as np


MODEL = "764.adaptive"
LABELS = (MODEL, "764.offset_mix", "764.robust_slope", "764.robust_ridge",
          "764.fixed", "764.no_interactions", "764.no_prior", "764.no_clipping")
LEVELS = np.array([0., .05, .10, .20, .40, .80])


def _layout(anchors, labels, fields, test):
    names = list(fields)
    # Study 762 contains the original 147 columns, their mapped copies and
    # ten scale controls. Never infer the families by examining response values.
    extra = [f"amplitude.{x:.2f}" for x in (.05,.10,.15,.25,.35,.50,1.)]
    if (len(names) != 304 or names[0] != "measured" or names[116] != "integrated"
            or not all(k.startswith(("688.","704.")) for k in names[1:116])
            or names[147:294] != ["mapped."+k for k in names[:147]]
            or names[294:] != extra+["origin_scale","ratio","shrunk_ratio"]):
        raise ValueError("Expected the ordered 762 donor library")
    if np.ndim(fields["measured"]) != 1:
        raise ValueError("Bad gene axis")
    n = len(fields["measured"])
    a, y, t = map(np.asarray, (anchors, labels, test))
    for ix in (a,t):
        if (ix.ndim != 1 or ix.dtype.kind not in "iu" or not len(ix)
                or ix.min() < 0 or ix.max() >= n or np.unique(ix).size != len(ix)):
            raise ValueError("Invalid or repeated row")
    if (np.intersect1d(a,t).size or y.shape != a.shape
            or y.dtype.kind not in "fiu" or not np.isfinite(y).all()):
        raise ValueError("Expected separate rows and one finite label per anchor")
    take = np.concatenate((a.astype(np.intp),t.astype(np.intp)))
    matrix = np.empty((len(take),len(names)+12),dtype=float,order="F")
    for j,key in enumerate(names):
        column = np.asarray(fields[key])
        if column.shape != (n,) or column.dtype.kind not in "fiu":
            raise ValueError("Malformed donor vector")
        matrix[:,j] = column[take]
    if not np.isfinite(matrix[:,:304]).all():
        raise ValueError("Nonfinite donor estimate")
    return y.astype(float), matrix


def _normalize(x,n):
    """Standardize in place using anchors only, ignoring zero-variation columns."""
    # Chunk the order statistics to limit scratch allocation on the dense fold.
    for j in range(0,x.shape[1],16):
        block = x[:,j:j+16]
        block -= np.median(block[:n],axis=0)
        scale = np.median(abs(block[:n]),axis=0)*1.4826
        constant = scale==0
        if np.any(constant):
            scale[constant] = block[:n,constant].std(axis=0)
        block[:,scale==0] = 0.
        block /= np.where(scale>0,scale,1.)
        np.clip(block,-4.,4.,out=block)
        block -= block[:n].mean(axis=0)


def _kernel(x,n):
    """Reuse the local feature buffer, weighting each block by prior energy."""
    mapped, measured = x[:,263], x[:,147]
    spread = np.mean(abs(x[:,264:294]-mapped[:,None]),axis=1)
    match = 1/(1+(mapped-measured)**2)
    gate = 1/(1+spread)
    agreement = np.column_stack((abs(mapped),abs(measured),np.tanh(mapped),np.tanh(measured),
                                 mapped*measured,match,spread,gate,
                                 mapped*match,measured*match,mapped*gate,measured*gate))
    _normalize(agreement,n)
    # 301 and 302 are origin_scale and ratio. Other auxiliary columns repeat
    # positive multiples of mapped.integrated or ratio after normalization.
    x[:,[116,0,263,147,301,302]] *= np.sqrt(.35/6)
    for start in (0,147):
        x[:,start+117:start+147] *= np.sqrt(.30/60)
        x[:,start+1:start+116] *= np.sqrt(.15/230)
    x[:,294:301] = 0.
    x[:,303] = 0.
    x[:,304:] = agreement*np.sqrt(.20/12)


def _ridge(x,y,penalty):
    """Six robust free-intercept iterations. Solve only the feature-sized system."""
    train = x[:len(y)]
    w = np.ones(len(y))
    for _ in range(6):
        total = w.sum()
        xbar = w@train/total
        ybar = w@y/total
        gram = -total*np.outer(xbar,xbar)
        for start in range(0,len(y),1024):
            part = train[start:start+1024]
            gram += part.T@(part*w[start:start+1024,None])
        gram.flat[::len(gram)+1] += penalty
        beta = np.linalg.solve(gram,train.T@(w*(y-ybar)))
        residual = y-ybar-(train@beta-xbar@beta)
        w = 1./np.sqrt(1.+(residual/.5)**2)
    return x@beta


def _ensemble(x,targets):
    """Integrate residual noise and slope variance, sharing one eigensystem."""
    n = len(targets)
    train = x[:n]
    centered = targets-targets.mean(axis=0)
    # Matrix determinant lemma and Woodbury avoid an n by n inversion.
    spectrum,basis = np.linalg.eigh(train.T@train)
    spectrum = np.maximum(0.,spectrum)
    proj = basis.T@(train.T@centered)
    denom = 1.+np.outer(LEVELS**2,spectrum)
    gain = LEVELS[:,None]**2/denom
    residual = np.maximum(0.,np.sum(centered**2,axis=0)-gain@(proj**2))
    evidence = -.5*np.log(denom).sum(axis=1,keepdims=True)
    evidence = evidence-(2.+(n-1)/2)*np.log1p(residual*.5)
    weights = np.exp(evidence-evidence.max(axis=0))
    weights /= weights.sum(axis=0)
    multiplier = gain.T@weights
    fixed = gain[LEVELS==.20].ravel()*proj[:,0]
    coefficients = basis@np.column_stack((multiplier*proj,fixed))
    return x@coefficients


def forecast(anchors, labels, fields, test):
    """Predict in test order. Only rows indexed by anchors supply recipient labels."""
    y,design = _layout(anchors,labels,fields,test)
    x = design[:,:304]
    n = len(y)
    center = np.median(y)
    y -= center
    scale = 1.4826*np.median(abs(y)) or np.std(y)
    if not scale:
        return {key:np.full(len(test),center) for key in LABELS}

    # Retain exact physical offsets before replacing columns by dimensionless features.
    offsets,loss = np.empty((2,x.shape[1]))
    for j,column in enumerate(x.T):
        residual = y-column[:n]
        offsets[j] = np.median(residual)
        loss[j] = np.abs(residual-offsets[j]).mean()
    weights = np.exp(-np.sqrt(n)*(loss-loss.min())/scale)
    weights /= weights.sum()
    mixture = center + x[n:]@weights + offsets@weights
    prior = x[:,263].copy()
    prior = (prior-np.median(prior[:n]))/scale
    y /= scale

    def recenter(curve):
        return center + scale*(curve[n:]+np.median(y-curve[:n]))

    _normalize(x,n)
    slope = _ridge(x[:,263:264],y,4.)
    # Penalty 25 on X / sqrt(p) is equivalent to 25*p on X.
    ridge = _ridge(x,y,25.*x.shape[1])
    _kernel(design,n)
    clipped = y.clip(-4.,4.)
    residual = clipped-prior[:n]
    fits = _ensemble(design,np.column_stack((residual,clipped,y-prior[:n])))
    x /= np.sqrt(.80)
    reduced = _ensemble(x,residual[:,None])
    outputs = (recenter(prior+fits[:,0]),mixture,recenter(slope),recenter(ridge),
               recenter(prior+fits[:,3]),recenter(prior+reduced[:,0]),
               recenter(fits[:,1]),recenter(prior+fits[:,2]))
    if not np.isfinite(outputs).all():
        raise ArithmeticError("Nonfinite transfer estimate")
    return dict(zip(LABELS,outputs,strict=True))
