"""Fit equal-input survival and landmark rivals for the two-site sister-division test."""
import argparse
import json
from functools import partial
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler
from repeat_dynamics_model import clock_probability, make_clock
from repeat_hspc_sister_clock import HOURS, conditional_frailty, fit_shared, losses, shared_preparation

CONFIGS = [(n, f) for n in (1, 2, 4) for f in (False, True)]
ABLATIONS = ("independent", "no_founder", "no_long_lived", "exact_first_clock")


def weights(groups):
    values = np.asarray(groups)
    _, index, n = np.unique(values, return_inverse=True, return_counts=True)
    return 1 / n[index]


def horizon_labels(wait, event, h):
    positive = np.asarray(event, dtype=bool) & (wait <= h)
    return positive | (wait >= h), positive


def normalize_survival(survival):
    return np.minimum.accumulate(np.clip(survival, 0, 1), axis=1)


def empirical_survival(times, events, w, query):
    times, events, w = np.asarray(times), np.asarray(events, dtype=bool), np.asarray(w)
    order = np.argsort(times)
    ordered, event, wt = times[order], events[order], w[order]
    t, first = np.unique(ordered, return_index=True)
    risk = np.cumsum(wt[::-1])[::-1][first]
    event_mass = np.add.reduceat(event * wt, first)
    survival = np.r_[1., np.cumprod(1-np.clip(event_mass / np.maximum(risk, 1e-14), 0, 1))]
    return survival[np.searchsorted(t, query, side="right")]


def constant_survival(durations, events, sample_weights, horizons):
    # Censored intervals contribute time at risk through their last observation.
    rate = np.dot(sample_weights, events) / np.dot(sample_weights, durations)
    return np.exp(-rate * np.asarray(horizons))


def clock_input(frame):
    return frame[["age", "birth_hour", "frame_h"]].to_numpy(dtype=float)


def direct_input(train, query):
    all_rows = pd.concat([train, query], ignore_index=True)
    physical = all_rows[["age", "birth_hour", "decision_hour", "frame_h"]].to_numpy()
    states = sorted(train.state.unique())
    z = np.column_stack((physical, np.log1p(physical), *[(all_rows.state==s).astype(float) for s in states]))
    return z[:len(train)], z[len(train):]


def empirical_bank(train, query):
    x, q = direct_input(train, query)
    w = weights(train.group)
    durations, events = train.wait.to_numpy(), train.event.to_numpy(dtype=bool)
    scale = StandardScaler().fit(x, sample_weight=w)
    distance = np.mean((scale.transform(q)[:, None] - scale.transform(x)[None])**2, axis=2)
    out = {"landmark/KM_constant": np.tile(empirical_survival(durations, events, w, HOURS), (len(q),1)),
           "landmark/constant_hazard": np.tile(constant_survival(durations, events, w, HOURS), (len(q), 1))}
    for n in (12, 30, 75):
        n = min(len(train), n)
        ids = np.argsort(distance, axis=1, kind="stable")[:, :n]
        out[f"landmark/KM_neighbors_{n}"] = np.asarray([
            empirical_survival(durations[ind], events[ind], w[ind] / (0.25 + np.sqrt(distance[j, ind])), HOURS)
            for j, ind in enumerate(ids)
        ])
    return out


def parametric_bank(pairs, query):
    age = query.age.to_numpy()
    t = pairs[["t1","t2"]].to_numpy()
    e = pairs[["e1","e2"]].to_numpy()
    w = weights(pairs.group)
    totals = e.sum(1)
    out = {}
    tt, ee, ww = t.ravel(), e.ravel(), np.repeat(w, 2)
    out["order/constant_hazard"] = np.tile(constant_survival(tt, ee, ww, HOURS), (len(query), 1))
    base = empirical_survival(tt, ee, ww, age)
    later = empirical_survival(tt, ee, ww, age[:, None] + HOURS)
    # A small symmetric prior keeps the donor's last empirical jump from exhausting support.
    eps = 0.5 / (len(tt) + 1)
    out["order/empirical_KM"] = (later+eps)/(base[:, None]+eps)

    def loss_weibull(x, variance):
        scale, shape = np.exp(x[:2])
        h = (t / scale) ** shape
        loghaz = np.log(shape / scale) + (shape-1)*np.log(t / scale)
        ll = np.sum(e * loghaz, axis=1)
        if variance > 0:
            k = 1 / variance
            ll += gammaln(k+totals)-gammaln(k)-totals*np.log(k) - (k+totals)*np.log1p(h.sum(1)/k)
        else:
            ll -= h.sum(1)
        return -np.average(ll, weights=w)

    initial = np.log([24.,2.])
    bounds = [(np.log(3), np.log(140)), (np.log(.3), np.log(12))]
    indep = minimize(lambda x:loss_weibull(x, 0), initial, bounds=bounds).x
    fit = minimize(lambda x:loss_weibull(x, np.exp(x[2])), [*initial, 0.],
                   bounds=[*bounds, (np.log(.001), np.log(6))]).x
    out["order/Weibull"] = conditional_frailty(age, *np.exp(indep), 0)
    out["frailty/shared_gamma_Weibull"] = conditional_frailty(age, *np.exp(fit))
    clock = make_clock(pairs[["t1","e1","t2","e2"]].to_numpy())
    cdf, _, rho = clock
    for mix in (0., .5, .9):
        for r, label in ((0, "order"), (rho, "historical_family_refit")):
            out[f"{label}/Gaussian_copula_{mix}"] = np.column_stack(
                [1-clock_probability(partial(cdf, mix=mix), age, age, r, h) for h in HOURS])
    return out


def direct_bank(train, query):
    x, q = direct_input(train, query)
    w = weights(train.group)
    scale = StandardScaler().fit(x, sample_weight=w)
    x, q = scale.transform(x), scale.transform(q)
    # Fit the basis on varying continuous columns only; measured frame width can be constant.
    varying = np.ptp(x[:, :4], axis=0) > 1e-9
    basis = SplineTransformer(n_knots=4, degree=2)
    a = np.column_stack([x, basis.fit_transform(x[:, :4][:, varying])])
    b = np.column_stack([q, basis.transform(q[:, :4][:, varying])])
    out = {}
    for h in HOURS:
        known, y = horizon_labels(train.wait.to_numpy(), train.event.to_numpy(), h)
        ww = w[known] / w[known].mean()
        specifications = [(f"logistic_{c}", LogisticRegression(C=c, max_iter=500), x, q) for c in (.05, 1., 10.)]
        specifications.extend((f"spline_{c}", LogisticRegression(C=c, max_iter=500), a, b) for c in (.1, 1.))
        for leaf in (8, 24):
            specifications.extend([
                (f"extra_trees_{leaf}",ExtraTreesClassifier(n_estimators=96,min_samples_leaf=leaf,
                  max_features=1.,random_state=42,n_jobs=1),x,q),
                (f"forest_{leaf}",RandomForestClassifier(n_estimators=96,min_samples_leaf=leaf,
                  random_state=42,n_jobs=1),x,q),
                (f"boosted_{leaf}",HistGradientBoostingClassifier(max_iter=70,min_samples_leaf=leaf,
                 learning_rate=.05,random_state=42),x,q)])
        for label, model, z, zz in specifications:
            ys = y[known].astype(int)
            if np.unique(ys).size < 2:
                pred = np.full(len(q), (np.sum(ww*ys)+.5)/(ww.sum()+1))
            else:
                model.fit(z[known], ys, sample_weight=ww)
                pred = model.predict_proba(zz)[:, 1]
            out.setdefault("supervised/"+label, []).append(1-pred)
    return {k: normalize_survival(np.column_stack(v)) for k,v in out.items()}


def model_key(stages, founder):
    return f"shared_preparation/stages_{stages}/founder_{int(founder)}"


def candidate_bank(train, query):
    z, q = clock_input(train), clock_input(query)
    w = weights(train.group)
    result, parameters = {}, {}
    for n, founder in CONFIGS:
        key = model_key(n, founder)
        par = fit_shared(z, train.wait.to_numpy(), train.event.to_numpy(), w, n, founder)
        parameters[key] = par.tolist()
        result[key] = shared_preparation(q, par, n)
    return result, parameters


def archive_clock(path, query):
    age = query.age.to_numpy()
    out = {}
    with np.load(path) as old:
        for origin in ("min","clemson"):
            arr = old[origin+"_pairs"]
            cdf, _, rho = make_clock(arr)
            out["project_preexisting/"+origin] = np.column_stack([
                1-clock_probability(partial(cdf,mix=.5),age,age,rho,h) for h in HOURS])
    return out


def model_run(root, history):
    source = root/"source"
    train = pd.read_csv(source/"cord_development.csv",dtype={"group":str})
    query = pd.read_csv(source/"early.csv",dtype={"group":str})
    pairs = pd.read_csv(source/"cord_pair_lifetimes.csv",dtype={"group":str})
    candidate_scores = {model_key(n,f):{} for n,f in CONFIGS}
    oof = {key:np.zeros((len(train),4)) for key in candidate_scores}
    for group in sorted(train.group.unique()):
        test = train.group==group
        predictions, _ = candidate_bank(train[~test], train[test])
        for key, s in predictions.items():
            oof[key][test] = s
            candidate_scores[key][group] = float(losses(s,train.wait[test].to_numpy(),train.event[test].to_numpy()).mean())
    nominee = min(candidate_scores, key=lambda k:np.mean(list(candidate_scores[k].values())))
    n, founder = next(z for z in CONFIGS if model_key(*z)==nominee)
    out, parameters = candidate_bank(train,query)
    w = weights(train.group)
    for ablation in ABLATIONS:
        key = f"{nominee}/ablation/{ablation}"
        par = fit_shared(clock_input(train),train.wait.to_numpy(),train.event.to_numpy(),w,n,founder,ablation)
        parameters[key] = par.tolist()
        out[key] = shared_preparation(clock_input(query),par,n,ablation=="exact_first_clock")
    out.update(empirical_bank(train,query))
    out.update(parametric_bank(pairs,query))
    out.update(direct_bank(train,query))
    out.update(archive_clock(history,query))
    for penalty in (.1,1.):
        q = []
        for j,h in enumerate(HOURS):
            known, obs = horizon_labels(train.wait.to_numpy(),train.event.to_numpy(),h)
            as_logit = lambda s: np.log(np.clip(s,1e-5,1-1e-5)/np.clip(1-s,1e-5,1))
            x, z = direct_input(train,query)
            xx=np.column_stack([as_logit(oof[nominee][:,j]),np.log1p(x[:,:4])])
            zz=np.column_stack([as_logit(out[nominee][:,j]),np.log1p(z[:,:4])])
            model=LogisticRegression(C=penalty,max_iter=500).fit(xx[known],obs[known],sample_weight=w[known]/w[known].mean())
            q.append(1-model.predict_proba(zz)[:,1])
        out[f"empirical_corrected_shared_clock/{penalty}"]=normalize_survival(np.column_stack(q))
    names=list(out)
    values=np.stack([out[k] for k in names])
    np.savez_compressed(root/"classical.npz", ids=query.id.to_numpy(dtype=str), names=np.array(names), survival=values)
    (root/"selection.json").write_text(json.dumps({"nominee":nominee,"held_competitors_in_part":len(names),
                "fold_losses":candidate_scores,"parameters":parameters},indent=2,sort_keys=True)+"\n")
    print(nominee,{k:round(np.mean(list(v.values())),5) for k,v in candidate_scores.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("historical",type=Path)
    args=cli.parse_args()
    model_run(args.folder,args.historical)
