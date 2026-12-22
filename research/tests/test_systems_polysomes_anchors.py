"""Synthetic tests of sparse response calibration. No empirical data are loaded."""
from itertools import chain

import numpy as np
import pytest

from vhcell import systems_polysomes_anchors as model


LABELS = ("764.adaptive", "764.offset_mix", "764.robust_slope", "764.robust_ridge",
          "764.fixed", "764.no_interactions", "764.no_prior", "764.no_clipping")


def artificial(n=107):
    rng = np.random.default_rng(764)
    names = (["measured"] + [f"688.x{j}" for j in range(91)] + [f"704.x{j}" for j in range(24)]
             + ["integrated"] + [f"supervised{j}" for j in range(30)])
    signal = rng.normal(size=n)
    raw = {name:(signal+rng.normal(scale=.5,size=n)) for name in names}
    raw[names[1]] = np.zeros(n)
    raw[names[2]] = (signal>1.5).astype(float)
    mapped = {"mapped."+name:np.tanh(v)*.2 for name,v in raw.items()}
    ranked = mapped["mapped.integrated"]
    levels = {f"amplitude.{k:.2f}":5*k*ranked for k in (.05,.1,.15,.25,.35,.5,1.)}
    fields = dict(raw,**mapped,**levels,origin_scale=ranked*1.3,ratio=raw["integrated"]*.8,
                  shrunk_ratio=raw["integrated"]*.16)
    anchors = rng.permutation(n)[:32]
    test = np.setdiff1d(np.arange(n),anchors)[::2][::-1]
    y = signal[anchors]*.3+rng.normal(scale=.2,size=len(anchors))+1.
    y[0] += 5.
    return anchors,y,fields,test


def normalized(values, n):
    train = values[:n]
    median = np.median(train)
    scale = np.median(abs(train-median))*1.4826 or np.std(train)
    if np.ptp(train)==0:
        return np.zeros(len(values))
    z = ((values-median)/scale).clip(-4,4)
    return z-z[:n].mean()


def dual(x, y, amplitudes):
    """Literal covariance inversion on tiny fixtures, independent of production ridge."""
    gram = x@x.T
    weights, coefficients = [], []
    for tau in amplitudes:
        cov = np.eye(len(y)) + tau**2*gram
        inv = np.linalg.inv(cov)
        coefficients.append(tau**2*x.T@inv@y)
        weights.append(np.linalg.det(cov)**(-.5) *
                       (1 + y@inv@y/2)**(-2-(len(y)-1)/2))
    return np.average(coefficients,axis=0,weights=weights)


def direct(anchors, labels, fields, test):
    """Construct the registered groups from names and compute each model directly."""
    n = len(anchors)
    rows = np.r_[anchors,test]
    med = np.median(labels)
    scale = np.median(abs(labels-med))*1.4826
    y = (labels-med)/scale
    x = {name:normalized(v[rows],n) for name,v in fields.items()}
    u, v = x["mapped.integrated"],x["mapped.measured"]
    others = [x[f"mapped.supervised{j}"] for j in range(30)]
    spread = np.mean([abs(u-k) for k in others],axis=0)
    match = 1/(1+(u-v)**2)
    gate = 1/(1+spread)
    extras = [abs(u),abs(v),np.tanh(u),np.tanh(v),u*v,match,spread,gate,
              u*match,v*match,u*gate,v*gate]
    def columns(names):
        return np.column_stack([x[key] for key in names])
    core = columns(["integrated","measured","mapped.integrated","mapped.measured",
                    "origin_scale","ratio"])
    trained = columns([k for k in x if "supervised" in k])
    external = columns([k for k in x if "688." in k or "704." in k])
    agreement = np.column_stack([normalized(v,n) for v in extras])
    linear = np.column_stack([np.sqrt(weight/f.shape[1])*f for weight,f in
                              ((.35,core),(.30,trained),(.15,external))])
    full = np.column_stack((linear,agreement*np.sqrt(.20/len(extras))))
    prior = fields["mapped.integrated"][rows]/scale

    def calibrate(pred):
        return med + scale*(pred[n:]+np.median(y-pred[:n]))

    def estimate(design,base,training,amplitudes=(0.,.05,.10,.20,.40,.80)):
        d = training-base[:n]
        beta = dual(design[:n],d-d.mean(),amplitudes)
        return calibrate(base+design@beta)

    clipped = y.clip(-4.,4.)
    offsets = {k:np.median(labels-v[anchors]) for k,v in fields.items()}
    error = [np.mean(abs(labels-v[anchors]-offsets[k])) for k,v in fields.items()]
    mixed = np.average([v[test]+offsets[k] for k,v in fields.items()],axis=0,
                       weights=np.exp(-np.sqrt(n)*np.array(error)/scale))
    def ridge(f,penalty):
        z = np.column_stack([np.ones(len(rows)),f])
        w = np.ones(n)
        for _ in range(6):
            gram = z[:n].T@np.diag(w)@z[:n]+np.diag([0.]+[penalty]*(z.shape[1]-1))
            coefficient = np.linalg.solve(gram,z[:n].T@np.diag(w)@y)
            w = (1+((y-z[:n]@coefficient)/.5)**2)**(-.5)
        return calibrate(z@coefficient)
    return dict(zip(LABELS,(
        estimate(full,prior,clipped), mixed,
        ridge(u,4.), ridge(columns(x)/np.sqrt(len(fields)),25.),
        estimate(full,prior,clipped,(.2,)),estimate(linear/np.sqrt(.8),prior,clipped),
        estimate(full,prior*0.,clipped),estimate(full,prior,y)),strict=True))


def test_equal_to_literal_anchor_covariance_and_free_intercept_controls():
    args = artificial()
    actual = model.forecast(*args)
    expected = direct(*args)
    assert tuple(actual) == LABELS and model.MODEL==LABELS[0]
    for key,value in actual.items():
        assert value.shape==args[-1].shape and value.dtype==np.float64 and np.isfinite(value).all()
        np.testing.assert_allclose(value,expected[key],atol=2e-11,rtol=0.)


def test_offset_equivariance_order_and_unrequested_rows():
    a,y,fields,t = artificial()
    for x in chain(fields.values(),(a,y,t)):
        x.flags.writeable = False
    baseline = model.forecast(a,y,fields,t)
    shifted = model.forecast(a[::-1],y[::-1]-8.,fields,t[::-1])
    unused = np.setdiff1d(np.arange(len(next(iter(fields.values())))),np.r_[a,t[:1]])
    isolated = {key:v.copy() for key,v in fields.items()}
    for field in isolated.values():
        field[unused] = np.nan
    one = model.forecast(a,y,isolated,t[:1])
    for key,val in baseline.items():
        np.testing.assert_allclose(shifted[key][::-1]+8.,val,atol=2e-11,rtol=0.)
        np.testing.assert_allclose(one[key],val[:1],atol=2e-11,rtol=0.)


def test_constant_labels_and_constant_duplicate_noise():
    a,y,fields,t = artificial()
    for pred in model.forecast(a,y*0.+.13,fields,t).values():
        np.testing.assert_array_equal(pred,np.full(len(t),.13))
    fields = {k:np.ones_like(v) for k,v in fields.items()}
    for pred in model.forecast(a,y,fields,t).values():
        np.testing.assert_allclose(pred,np.median(y),atol=1e-14)
    y[:] = 1.
    y[:2] = 2.
    for pred in model.forecast(a,y,fields,t).values():
        assert np.isfinite(pred).all()


@pytest.mark.parametrize("bad",["overlap","duplicate","float","outside","length","negative","nan",
                               "repeated","empty","missing","wrong_axis","order","bad_prior"])
def test_fail_closed(bad):
    a,y,x,t = artificial()
    if bad=="overlap": a[0]=t[0]
    if bad=="duplicate": a[0]=a[1]
    if bad=="repeated": t[0]=t[1]
    if bad=="float": t=t.astype(float)
    if bad=="outside": t[0]=107
    if bad=="negative": a[0]=-1
    if bad=="length": y=y[:-1]
    if bad=="nan": y[0]=np.inf
    if bad=="empty": t=t[:0]
    if bad=="missing": del x["integrated"]
    if bad=="wrong_axis": x["ratio"]=x["ratio"][:-1]
    if bad=="order": x=dict(reversed(x.items()))
    if bad=="bad_prior": x["mapped.measured"][a[4]]=np.nan
    with pytest.raises(ValueError):
        model.forecast(a,y,x,t)
