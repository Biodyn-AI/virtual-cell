"""Relative polysomal occupancy from independent paired RNA and ribosome evidence."""
import numpy as np
from scipy.special import gammainc, betainc, softmax
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TIMES = np.array([30., 60., 90.])


def mean(x, axis=0):
    return np.ma.masked_invalid(x).mean(axis=axis).filled(np.nan)


def median(x, axis):
    return np.ma.median(np.ma.masked_invalid(x), axis=axis).filled(np.nan)


def strata(x, support):
    if not support.any():
        return np.zeros(len(x), int)
    return np.searchsorted(np.quantile(x[support], [.2, .4, .6, .8]), x)


def noise_model(observations, abundance, *, multiplier=True, groups=True):
    """Use paired disagreement, preserving observations with only one replicate."""
    count = np.isfinite(observations).sum(0)
    diff = observations[0] - observations[1]
    eligible = (abundance > 0) & count.any(0)
    bins = strata(abundance, eligible) if groups else np.zeros(len(abundance), int)

    def variance(delta):
        distance = np.abs(delta[np.isfinite(delta)])
        return max(.05, np.median(distance)/(2**.5*.67448975) if distance.size else .05)**2

    v = np.full(len(bins), variance(diff))
    for k in np.unique(bins):
        selected = bins == k
        if np.isfinite(diff[:, selected]).sum() >= 20:
            v[selected] = variance(diff[:, selected])
    if multiplier:
        norm = (4 + np.nansum(diff**2, axis=0)/(2*v)) / (4 + np.isfinite(diff).sum(0))
        v *= np.clip(norm, .5, 6)
    return mean(observations), v/np.maximum(count, 1)


def latent(y, variance, *, single=False):
    """Marginal-likelihood mixture over response amplitudes and persistence times."""
    components = [(.16, 90)] if single else [(0, 1)] + [
        (sd, tau) for sd in (.04, .16, .64, 2.) for tau in (20, 90)]
    observed = np.isfinite(y)
    available = observed.any(0)
    weights = np.full(len(components), 1./len(components))
    loglik = np.zeros((y.shape[1], len(components)))
    conditional = np.zeros_like(loglik)
    # Group by actual observation pattern. Do not assign zero-valued pseudo-readings.
    for mask in np.unique(observed.T, axis=0):
        if not mask.any():
            continue
        idx = (observed.T == mask).all(1)
        time = TIMES[mask]
        signal = y[mask][:, idx].T
        errors = variance[mask][:, idx].T[:, :, None] * np.eye(len(time))
        for j, (sd, tau) in enumerate(components):
            joint = sd**2*np.exp(-abs(time[:,None] - time)/tau) + errors
            sol = np.linalg.solve(joint, signal[...,None])[...,0]
            loglik[idx,j] = -.5*(np.linalg.slogdet(joint)[1] + np.sum(signal*sol, axis=1))
            conditional[idx,j] = sol @ (sd**2 * np.exp(-abs(time-40)/tau))
    ll = loglik[available]
    for _ in range(80):
        counts = softmax(ll + np.log(weights), axis=1).sum(axis=0)
        weights = (1 + counts)/(len(components) + len(ll))
    resp = softmax(loglik + np.log(weights), axis=1)
    return np.clip(np.sum(resp*conditional, axis=1), -3, 3), weights


def convert(x, loading, shape=2., threshold=2):
    """Log2 ratio of binding probabilities for at least threshold ribosomes."""
    def logp(lam):
        p = (gammainc(threshold, lam) if np.isinf(shape) else
             betainc(threshold, shape, lam/(shape+lam)))
        return np.log2(p)
    return logp(loading*2**(x/2)) - logp(loading*2**(-x/2))


def linear(profiles):
    """Interpolate to 40 minutes with flat continuation at either edge."""
    good = np.isfinite(profiles)
    out = np.full(profiles.shape[1], np.nan)
    for mask in np.unique(good.T, axis=0):
        selected = (good.T == mask).all(1)
        if mask.any():
            t = TIMES[mask]
            w = np.array([np.interp(40, t, e) for e in np.eye(len(t))])
            out[selected] = w @ profiles[mask][:, selected]
    return out


def crossfit(features, targets, factory):
    """Estimate one replicate from the other, excluding both copies of each held gene."""
    index = np.arange(features.shape[1]) % 5
    output = np.full((2,len(index)), np.nan)
    other = targets[::-1,:2].transpose(0,2,1)
    labels = np.isfinite(other).all(axis=2)
    visible = np.isfinite(targets).any(axis=1)
    for fold in range(5):
        train = labels & (index != fold)
        held = visible & (index == fold)
        if held.any():
            model = factory().fit(features[train], other[train])
            output[held] = model.predict(features[held]) @ np.array([2/3, 1/3])
    return mean(output)


def tree_features(source, lengths):
    features = []
    for key in ("rna","footprint","te"):
        x = source[key+"_by_rep"]
        z = np.clip(x-median(x,2)[:,:,None], -3, 3)
        features.extend((np.nan_to_num(z), np.isfinite(x)))
    for k in ("tpm_rna","tpm_footprint"):
        x = np.log2(1 + source[k]).reshape(2, 6, -1)
        features.append(np.minimum(np.nan_to_num(x), 20))
    features.append(np.broadcast_to(np.log2(lengths), (2,1,len(lengths))))
    return np.concatenate(features,axis=1).transpose(0,2,1)


def center(x, support):
    out = np.zeros_like(x, dtype=float)
    if support.any():
        out[support] = x[support] - np.median(x[support])
    return out


def forecasts(source, lengths):
    """Issue a single prior and all frozen biological and statistical controls."""
    rna, fp = source["tpm_rna"], source["tpm_footprint"]
    abundance = np.fmin(mean(rna,(0,1,2)), mean(fp,(0,1,2)))
    with np.errstate(divide="ignore", invalid="ignore"):
        density = median(np.log2(fp/rna).reshape(-1,len(lengths)), 0)
    d = np.clip(center(density, np.isfinite(density)), -3, 3)
    raw = source["te_by_rep"]
    obs = np.clip(raw - median(raw, 2)[:,:,None], -3, 3)
    supported = np.isfinite(obs).any(axis=(0,1))
    common_length = np.median(lengths)

    def rate(length=lengths, relative=d, factor=1.):
        return np.clip(.53 * (3*length/100.) * 2**(.5*relative) * factor, .25, 30.)

    def shuffle(x):
        y = x.copy()
        y[supported] = np.random.default_rng(688).permutation(x[supported])
        return y

    def occupancy(x, load, threshold=2, shape=2, support=supported):
        return center(convert(x, load, shape, threshold), support)

    mu, variance = noise_model(obs, abundance)
    x, weights = latent(mu, variance)
    loading = rate()
    field = dict(occupancy=occupancy(x, loading), zero=np.zeros_like(x))
    for value in (1,5,20):
        field[f"plus{value}"] = np.full_like(x, value/100)
        field[f"minus{value}"] = np.full_like(x, -value/100)
    field["direct"] = x
    field["direct_center"] = center(x, supported)
    for k in (5,10,25,50,200):
        field[f"direct_{k}"] = field["direct_center"]*(k/100)
    field["uncentered"] = convert(x, loading)
    for name, shape in (("geometric",1),("shape5",5),("poisson",np.inf)):
        field[name] = occupancy(x, loading, shape=shape)
    for threshold in (1,3):
        field[f"threshold{threshold}"] = occupancy(x, loading, threshold)
    for name, load in (("half",rate(factor=.5)), ("double",rate(factor=2)),
                       ("no_density",rate(relative=0)), ("no_length",rate(length=common_length)),
                       ("constant_loading",rate(length=common_length, relative=0)),
                       ("shuffle_density",rate(relative=shuffle(d))),
                       ("shuffle_length",rate(length=shuffle(lengths))),
                       ("shuffle_loading",shuffle(loading))):
        field[name] = occupancy(x, load)
    field["shuffle_response"] = occupancy(shuffle(x), loading)
    early = obs.copy()
    early[:,2] = np.nan
    for name, values, mod, groups in [
            ("no_multiplier",obs,False,True), ("pooled_noise",obs,False,False),
            ("no_source_center",np.clip(raw,-3,3),True,True), ("early",early,True,True)]:
        other, _ = latent(*noise_model(values,abundance,multiplier=mod,groups=groups))
        field[name] = occupancy(other, loading, support=np.isfinite(values).any(axis=(0,1)))
    field["single_kernel"] = occupancy(latent(mu,variance,single=True)[0], loading)
    blocks = 5*strata(lengths,supported) + strata(d,supported)
    block = np.zeros_like(x)
    for k in np.unique(blocks[supported]):
        idx = supported & (blocks == k)
        block[idx] = x[idx].mean()
    field["block"] = block
    for key in ("rna", "footprint", "te", "author_te"):
        z = source[key] if key=="author_te" else mean(source[key+"_by_rep"])
        for j,t in enumerate(TIMES):
            field[f"{key}_{int(t)}min"] = np.nan_to_num(z[j])
        field[f"mean_{key}"] = np.nan_to_num(mean(z))
        interpolated = linear(z)
        field[f"interpolate_{key}"] = np.nan_to_num(interpolated)
        centered = center(interpolated,np.isfinite(interpolated))
        field[f"center_{key}"] = centered
        for k in (10,25,50,100,250,500):
            field[f"center_{key}_{k}"] = centered*(k/1000)
    field["strict_te"] = np.nan_to_num(linear(source["te"]))
    field["clipped_linear"] = np.nan_to_num(linear(mu))
    field["clipped_occupancy"] = occupancy(field["clipped_linear"], loading)
    features = tree_features(source,lengths)
    for key, factory in [
            ("ridge", lambda: make_pipeline(StandardScaler(), Ridge(alpha=64))),
            ("trees", lambda: ExtraTreesRegressor(n_estimators=128, min_samples_leaf=16,
                                                   max_features=.8, n_jobs=1, random_state=688))]:
        est = crossfit(features,obs,factory)
        field[key] = center(est,supported)
        field[key+"_occupancy"] = occupancy(est,loading)
    diagnostic = dict(support=supported, weights=weights, lengths=lengths, d=d, loading=loading,
                      latent=x, observation=mu, variance=variance)
    return field, diagnostic
