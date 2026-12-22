"""Forecast isotope profiles using ordinary and carbon-pool-specific historical models."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor

from multitask_carbon import (carbon_transitions, grouped_losses, profile_distance, project_profiles,
                              reference_forecasts, shared_forecasts)
from vhcell.landmark_transfer import group_folds


def encode_pool(profiles, blocks):
    """Separate the unlabeled pool from the relative distribution of labeled species."""
    parts = []
    for s in blocks.values():
        p = profiles[:, s]
        enriched = np.clip(1 - p[:, :1], 0.001, 0.999)
        shape = np.log(np.maximum(p[:, 1:], 0.001))
        parts.extend((np.log(enriched / (1 - enriched)), shape - shape.mean(axis=1, keepdims=True)))
    return np.hstack(parts)


def decode_pool(encoded, blocks):
    parts = []
    for s in blocks.values():
        z = encoded[:, s]
        enriched = expit(z[:, :1])
        shape = np.exp(z[:, 1:] - z[:, 1:].max(axis=1, keepdims=True))
        parts.extend((1 - enriched, enriched * shape / shape.sum(axis=1, keepdims=True)))
    return np.hstack(parts)


def ridge(x, y, q, penalty):
    scale = np.maximum(x.std(axis=0), 0.01)
    design = (x - x.mean(axis=0)) / scale
    cross = design.T @ (y - y.mean(axis=0))
    coef = np.linalg.solve(design.T @ design + penalty * x.shape[1] * np.eye(x.shape[1]), cross)
    return y.mean(axis=0) + (q - x.mean(axis=0)) / scale @ coef


def pool_forecasts(x, y, q, blocks):
    for transform in ("sqrt", "composition"):
        if transform == "sqrt":
            tx, ty, tq = (np.sqrt(v) for v in (x, y, q))
        else:
            tx, ty, tq = (encode_pool(v, blocks) for v in (x, y, q))
        for anchor in ("level", "change"):
            for penalty in (0.03, 0.3, 3.0):
                z = ridge(tx, ty - tx if anchor == "change" else ty, tq, penalty)
                if anchor == "change":
                    z += tq
                pred = (project_profiles(np.maximum(z, 0)**2, blocks) if transform == "sqrt"
                        else decode_pool(z, blocks))
                yield transform + "_" + anchor, str(penalty), pred
    # A finite labeled pool saturates. Fit its plateau on historical lines only,
    # then transfer the historical mean change in the distribution of labeled atoms.
    for ratio in (2, 4):
        pred = []
        for s in blocks.values():
            hist, late, query = x[:, s], y[:, s], q[:, s]
            e0, e1, eq = (1-v[:, 0] for v in (hist, late, query))
            grid = np.linspace(.05, 1, 96)
            def change(e, cap):
                return np.where(e < cap, cap * (1-(1-np.minimum(e/cap, 1))**ratio), e)
            plateau = min(grid, key=lambda cap: abs(change(e0, cap) - e1).mean())
            amount = np.clip(change(eq, plateau) + np.median(e1-change(e0, plateau)), 0, 1)
            shape_change = late[:, 1:]/np.maximum(e1[:,None], .001) - hist[:, 1:]/np.maximum(e0[:,None], .001)
            new_shape = project_profiles(query[:, 1:]/np.maximum(eq[:,None], .001) + shape_change.mean(axis=0),
                                         {"labeled": slice(0, s.stop - s.start - 1)})
            pred.append(np.column_stack((1 - amount, amount[:,None] * new_shape)))
        yield "turnover", str(ratio), np.hstack(pred)
    if "Fum" in blocks and "Mal" in blocks:
        f, m = blocks["Fum"], blocks["Mal"]
        joint = {"pool":slice(0,5)}
        for intensity in (0.01, 0.1, 1.0):
            pred = carbon_transitions(x, y, q, intensity, blocks)
            common = carbon_transitions(np.vstack((x[:, f], x[:, m])), np.vstack((y[:, f], y[:, m])),
                                        .5*(q[:, f]+q[:, m]), intensity, joint)
            # Retain historical differences between measured pools after sharing
            # their carbon transition; their mitochondrial/cytosolic mixtures may differ.
            difference = y[:, f]-y[:, m]
            offset = ridge(x[:,f]-x[:,m], difference, q[:,f]-q[:,m], 1)
            pred[:, f], pred[:, m] = common+.5*offset, common-.5*offset
            yield "shared_four_carbon", str(intensity), project_profiles(pred, blocks)


def forecast_bank(x, y, groups, q, blocks):
    bank = {(k, setting):z for k,setting,z in reference_forecasts(x,y,q,blocks)}
    for mode in ("levels", "changes"):
        target = y if mode == "levels" else y - x
        for leaf in (2, 6):
            forest = ExtraTreesRegressor(n_estimators=80, min_samples_leaf=leaf, random_state=261206,n_jobs=1)
            forecast = forest.fit(x,target).predict(q)
            bank["trees_"+mode, str(leaf)] = project_profiles(forecast if mode=="levels" else q+forecast, blocks)
    for k,v in shared_forecasts(x,y,groups,q,metabolites=blocks).items():
        bank[k, "fixed"] = v
    special = set()
    for k, setting, z in pool_forecasts(x,y,q,blocks):
        bank[k,setting] = z
        special.add(k)
    return bank, special


def fit_mixture(bank, truth, row_mass, prior=None):
    """Minimize smooth absolute error under a simplex constraint on the weights."""
    methods, rows, width = bank.shape
    center = np.full(methods, 1/methods) if prior is None else prior
    err = (bank - truth).reshape(methods, rows*width)
    mass = np.repeat(row_mass/row_mass.sum(), width)/width
    strength = 0.001 if prior is None else 0.008
    def objective(w):
        dev = w @ err
        smooth = np.sqrt(dev*dev + 1e-8)
        return (smooth@mass + strength * np.sum((w-center)**2),
                err @ (mass*dev/smooth) + 2*strength*(w-center))
    solve = minimize(objective, center, method="SLSQP", jac=True, bounds=[(0,1)]*methods,
                     constraints=[dict(type="eq",fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],
                     options={"maxiter":200,"ftol":1e-11})
    if not solve.success:
        raise RuntimeError(solve.message)
    w = np.maximum(solve.x, 0)
    return w/w.sum()


def stack_for_profiles(bank, weights, blocks):
    return np.hstack([np.einsum("m,mnk->nk", weights[name], bank[:, :, block])
                      for name,block in blocks.items()])


def train_bank(x, y, groups, q, blocks):
    groups = np.asarray(groups)
    fold = group_folds(groups)
    oof = {}
    for test_fold in np.unique(fold):
        test = fold==test_fold
        batch, special = forecast_bank(x[~test], y[~test], groups[~test], x[test], blocks)
        for key, value in batch.items():
            if key not in oof:
                oof[key] = np.empty_like(y)
            oof[key][test] = value
    risks = {key:float(grouped_losses(groups,profile_distance(value,y,blocks))[1].mean())
             for key,value in oof.items()}
    keys = sorted({k for k,_ in oof})
    settings = {k:min(((v,s) for (m,s),v in risks.items() if m==k))[1] for k in keys}
    all_forecasts, _ = forecast_bank(x,y,groups,q,blocks)
    forecasts = {k:all_forecasts[k,s] for k,s in settings.items()}
    _, ix, counts = np.unique(groups,return_inverse=True,return_counts=True)
    mass = 1/counts[ix]
    weights = {}
    for name in ("generic_stack", "carbon_pool_stack"):
        members = [k for k in keys if k not in special or name == "carbon_pool_stack"]
        historical = np.stack([oof[k,settings[k]] for k in members])
        shared = fit_mixture(historical,y,mass)
        w = {k:fit_mixture(historical[:,:,s],y[:,s],mass,shared) for k,s in blocks.items()}
        forecasts[name] = stack_for_profiles(np.stack([forecasts[k] for k in members]),w,blocks)
        weights[name] = dict(members=members,weights={k:v.tolist() for k,v in w.items()})
    return forecasts,dict(settings=settings,weights=weights)
