"""Estimate which RNA changes have support from an independent EGF intervention."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

NAMES = ('anchor_only', 'anchor_mean', 'anchor_insert', 'anchor_source', 'anchor_joint',
         'anchor_overlap', 'anchor_sign', 'anchor_logistic', 'anchor_reverse',
         'anchor_gate', 'anchor_shuffle', 'anchor_transport')
BOOST = dict(max_iter=64, learning_rate=.06, max_leaf_nodes=8, min_samples_leaf=64,
             l2_regularization=1., max_bins=128, early_stopping=False, random_state=612)


def folds(n):
    split = np.empty(n, dtype=int)
    split[np.random.default_rng(612).permutation(n)] = np.arange(n) % 2
    return split


def shuffled(anchor, split):
    """Keep availability intact and never transfer a value across fitted gene panels."""
    out = anchor.copy()
    rng = np.random.default_rng(1612)
    for group in range(2):
        rows = (split==group) & np.isfinite(anchor)
        out[rows] = rng.permutation(anchor[rows])
    return out


def adjust(y, fit):
    """Center and estimate column scales on the calibration half only."""
    centered = np.empty(y.shape, dtype=float)
    scale = np.empty(y.shape[1])
    for j, column in enumerate(y.T):
        valid = column[fit & np.isfinite(column)]
        center = np.median(valid) if len(valid) else 0.
        centered[:, j] = np.clip(column-center, -3, 3)
        scale[j] = max(.05, np.median(abs(valid-center))/.67449) if len(valid) else .05
    return centered, scale


def basis(half, times):
    rate = np.log(2.)/np.where(np.isfinite(half) & (half>0), half, 240.)
    t = np.asarray(times)
    waves = []
    for left, right in ((0,30), (30,90), (90,180), (180,np.inf), (0,np.inf), (30,np.inf)):
        duration = np.maximum(0., np.minimum(t, right)-left)
        after = np.maximum(0., t-right)
        wave = -np.expm1(-rate[:,None]*duration)*np.exp(-rate[:,None]*after)
        peak = wave.max(axis=1, keepdims=True)
        waves.append(wave/np.where(peak>0, peak, 1.))
    matrix = np.stack(waves, axis=2)
    scale = np.sqrt((matrix**2).sum(axis=2).mean(axis=1))
    return matrix/scale[:,None,None]


def overlap(matrix, knot):
    normalized = matrix/np.linalg.norm(matrix, axis=2, keepdims=True)
    cosine = np.einsum('ntp,np->nt', normalized, normalized[:,knot])
    return np.minimum(1., cosine**2)


def solve(matrix, columns, y, noise):
    """Fit all genes at once, keeping equal-clock assay measurements separate."""
    valid = np.isfinite(y)
    observed = np.where(valid, y, 0.)
    v = (observed**2-valid*noise**2).sum(axis=1)/np.maximum(1, valid.sum(axis=1))
    weight = np.maximum(v, 0.)[:,None]*valid/noise**2
    design = matrix[:,columns]
    gram = np.eye(design.shape[2]) + np.einsum('nti,ntj,nt->nij', design, design, weight)
    rhs = np.einsum('nti,nt->ni', design, weight*observed)
    beta = np.linalg.solve(gram, rhs[:,:,None])[:,:,0]
    return np.einsum('nti,ni->nt', matrix, beta)


def _interpolate(t, measurements, query):
    out = np.empty((len(measurements), len(query)))
    clock = np.concatenate(([0.], t))
    rows = np.column_stack((np.zeros(len(measurements)), measurements))
    for i, row in enumerate(rows):
        valid = np.isfinite(row)
        out[i] = np.interp(query, clock[valid], row[valid])
    return out


def simple(training, anchor, minutes):
    finite = np.isfinite(anchor)
    only = np.where(finite, anchor, 0.)[:,None]*np.minimum(1., minutes/120.)
    means, inserts = [], []
    for _, t, y in training:
        raw = _interpolate(t, y, minutes)
        means.append(np.where(finite[:,None], .5*(raw+only), raw))
        grid = np.union1d(t, [120])
        merged = np.full((len(y), len(grid)), np.nan)
        merged[:,np.searchsorted(grid,t)] = y
        existing = merged[:,np.searchsorted(grid,120)]
        existing[finite] = np.where(np.isfinite(existing[finite]),
                                    .5*(existing[finite]+anchor[finite]), anchor[finite])
        inserts.append(_interpolate(grid, merged, minutes))
    return dict(anchor_only=only, anchor_mean=np.mean(means, axis=0),
                anchor_insert=np.mean(inserts, axis=0))


def rotations(w):
    """Balance each true pairing with eight different circular misalignments."""
    if len(w)<9:
        raise ValueError('Require at least nine pairs')
    values = np.concatenate([np.roll(w, k*len(w)//9) for k in range(9)])
    aligned = np.arange(len(values))<len(w)
    return values, np.tile(np.arange(len(w)),9), aligned.astype(int), np.where(aligned,1.,1./8)


def support(probability):
    return np.maximum(0., 2.-1./np.maximum(1e-12, probability))


def _features(w, index, h, knot, linear, half, variance):
    direct = np.column_stack((w,h[index,knot],linear[index]))
    features = [direct, abs(direct), np.log(half[index]), abs(h[index]).max(axis=1)]
    for x in h[index].T:
        features.extend((x, x*w, abs(x-w), 2*x*w/(x*x+w*w+variance)))
    return np.column_stack(features)


def _evidence(h, w, fit, paired, knot, linear, half, variance, logistic):
    """Train only on calibration genes. Missing pairs get a fallback downstream."""
    train = np.flatnonzero(fit & paired)
    test = np.flatnonzero(~fit & paired)
    learned, baseline = np.zeros(len(h)), np.zeros(len(h))
    if len(train)<9 or not len(test):
        return learned, baseline
    shifted, rows, label, weight = rotations(w[train])
    x = _features(shifted, train[rows], h, knot, linear, half, variance)
    query = _features(w[test], test, h, knot, linear, half, variance)
    classifier = HistGradientBoostingClassifier(loss='log_loss', **BOOST)
    classifier.fit(x, label, sample_weight=weight)
    learned[test] = support(classifier.predict_proba(query)[:,1])
    if logistic:
        normalizer = StandardScaler().fit(x, sample_weight=weight)
        linear_model = LogisticRegression(C=1., solver='lbfgs', max_iter=500)
        linear_model.fit(normalizer.transform(x), label, sample_weight=weight)
        baseline[test] = support(linear_model.predict_proba(normalizer.transform(query))[:,1])
    return learned, baseline


def _reverse(training, y, w, fit, minutes):
    """Conditional source medians given the independently observed anchor alone."""
    valid = ~fit & np.isfinite(w)
    values = np.zeros((len(w), len(minutes)))
    if not valid.any():
        return values
    start = 0
    for _, t, _ in training:
        predictions = np.empty((valid.sum(), len(t)))
        for j in range(len(t)):
            obs = y[:,start+j]
            paired = fit & np.isfinite(obs) & np.isfinite(w)
            if paired.sum()<64:
                predictions[:,j] = np.median(obs[paired]) if paired.any() else 0.
            else:
                model = HistGradientBoostingRegressor(loss='absolute_error', **BOOST)
                model.fit(w[paired,None], obs[paired])
                predictions[:,j] = model.predict(w[valid,None])
        values[valid] += _interpolate(t, predictions, minutes)/len(training)
        start += len(t)
    return values


def _forecast_fold(training, half, anchor, scrambled, minutes, fit):
    clock = np.concatenate([t for _,t,_ in training])
    grid = np.union1d(clock, [120])
    knot = np.searchsorted(grid, 120)
    positions = np.searchsorted(grid, clock)
    matrix = basis(half, grid)
    shared = overlap(matrix, knot)
    y, noise = adjust(np.column_stack([obs for _,_,obs in training]), fit)
    source = solve(matrix, positions, y, noise)
    observed = np.isfinite(y)
    available = observed.any(axis=1)
    paired = available & np.isfinite(anchor)
    supported = np.zeros_like(source, dtype=bool)
    raw = np.zeros(len(anchor))
    start = 0
    for _, t, _ in training:
        raw += _interpolate(t, y[:,start:start+len(t)], [120])[:,0]/len(training)
        start += len(t)
    for index, valid in zip(positions, observed.T):
        supported[:,index] |= valid
    out = {'anchor_source':_interpolate(grid, np.where(supported, source, np.nan)[~fit], minutes)}
    supported[:,knot] |= np.isfinite(anchor)

    for random, extra in ((False,anchor), (True,scrambled)):
        centered, scale = adjust(extra[:,None], fit)
        w = centered[:,0]
        joint = solve(matrix, np.r_[positions,knot], np.column_stack((y,w)), np.r_[noise,scale])
        variance = scale[0]**2 + np.median(noise)**2
        learned, simple_gate = _evidence(source, w, fit, paired, knot, raw, half, variance, not random)

        def combine(gate, amplitude):
            return (1-shared)*source + shared*gate[:,None]*amplitude

        def project(values):
            # Neither single-source direction may silently erase the only usable evidence.
            fallback = np.where(available[:,None], source, joint)
            chosen = np.where(paired[:,None], values, fallback)
            return _interpolate(grid, np.where(supported, chosen, np.nan)[~fit], minutes)

        out['anchor_shuffle' if random else 'anchor_transport'] = project(combine(learned,joint))
        if not random:
            direct = source[:,knot]
            agreement = np.maximum(0.,2*direct*w)/(direct**2+w**2+variance)
            out['anchor_joint'] = project(joint)
            out['anchor_overlap'] = project(combine(np.ones(len(w)),joint))
            out['anchor_sign'] = project(combine(agreement,joint))
            out['anchor_logistic'] = project(combine(simple_gate,joint))
            out['anchor_gate'] = project(combine(learned,source))
            reverse = _reverse(training, y, w, fit, minutes)[~fit]
            out['anchor_reverse'] = np.where(np.isfinite(w[~fit,None]), reverse, out['anchor_source'])
    return out


def forecasts(training, genes, minutes, half, anchor):
    """Return all registered methods as [gene, time] matrices in the original order."""
    n = len(genes)
    if (len(training) not in (1,2) or n<2 or len(set(genes))!=n or half.shape!=(n,) or
            anchor.shape!=(n,) or np.isinf(anchor).any() or np.any(minutes<0) or
            not np.isfinite(minutes).all()):
        raise ValueError('Invalid transfer design')
    for labels,t,y in training:
        if (not np.array_equal(genes,labels) or y.shape!=(n,len(t)) or not len(t)
                or min(t)<=0 or (np.diff(t)<=0).any() or not np.isfinite(t).all() or np.isinf(y).any()):
            raise ValueError('Invalid or misaligned training assay')
    half = np.where(np.isfinite(half) & (half>0), half, 240.)
    out = simple(training, anchor, minutes)
    split = folds(n)
    scrambled = shuffled(anchor, split)
    for name in NAMES[3:]:
        out[name] = np.full((n,len(minutes)),np.nan)
    for group in range(2):
        prediction = split==group
        values = _forecast_fold(training, half, anchor, scrambled, minutes, ~prediction)
        for name, estimate in values.items():
            out[name][prediction] = estimate
    if tuple(out)!=NAMES or not all(np.isfinite(values).all() for values in out.values()):
        raise ArithmeticError('Incomplete prediction')
    return out
