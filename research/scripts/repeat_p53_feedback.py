"""Conventional and periodic p53 predictions from the registered earlier measurements."""
import io
import sys
import numpy as np


def scales(z):
    spread = np.ptp(np.quantile(z, [.1, .9], axis=1), axis=0)
    positive = spread[spread>0]
    floor = max(1e-10, .1*np.median(positive)) if len(positive) else 1.
    return np.maximum(spread, floor)


def harmonic(z, period, decay, penalty):
    # A stable linear oscillator projects three 40-minute steps beyond the last measured input.
    t = np.arange(z.shape[1], dtype=float) - (z.shape[1]-1)
    w = 2*np.pi/period
    design = np.column_stack([np.ones(len(t)), np.cos(w*t), np.sin(w*t)])
    weights = decay**(-t)
    precision = design.T @ (design*weights[:,None]) + np.diag([0,penalty,penalty])
    beta = np.linalg.solve(precision, design.T * weights) @ z.T
    projection = np.array([1.,np.cos(3*w),np.sin(3*w)]) @ beta
    error = np.average((z-beta.T@design.T)**2, axis=1, weights=weights)
    return projection, error


def calendar_bank(z, fields):
    last, spread = z[:,-1], scales(z)
    bank = dict(persistence=last, historical_mean=z.mean(axis=1), historical_median=np.median(z,axis=1),
                recent_mean=z[:,-3:].mean(axis=1), recent_median=np.median(z[:,-3:],axis=1))
    slope = (last-z[:,-3])/2
    for damp in (.25,.5,1.):
        bank[f"local_slope_{damp}"] = last+3*damp*slope
    for period in (6,7,8,9,10):
        bank[f"repeat_{period}"] = z[:,(-1+3-period)]
        bank[f"repeat_shrunk_{period}"] = .5*(last+bank[f"repeat_{period}"])
    oscillators, losses=[],[]
    for period in (6,7,8,9,10,12):
        pred, loss = harmonic(z, period, 1, .3)
        bank[f"sinusoid_{period}"] = pred
        oscillators.append(pred);losses.append(loss)
    errors = np.array(losses).T/spread[:,None]**2
    individual = np.exp(-15*(errors-errors.min(axis=1,keepdims=True)))
    osc=np.array(oscillators).T
    bank["oscillator_ensemble"]=(osc*individual).sum(axis=1)/individual.sum(axis=1)
    group_weight = np.empty_like(individual)
    for group in np.unique(fields):
        rows = fields==group
        risk=np.median(errors[rows],axis=0)
        group_weight[rows]=np.exp(-15*(risk-risk.min()))
    group_weight *= np.sqrt(individual)
    bank["pooled_oscillator"] = (osc*group_weight).sum(axis=1)/group_weight.sum(axis=1)
    # Discount slow baseline shifts by anchoring the periodic change to the most recent level.
    current, _ = harmonic(z[:,:-3], 8, 1, .3)
    bank["oscillator_innovation"] = bank["pooled_oscillator"]+.5*(last-current)
    for lag in (2, 3):
        predicted = []
        for row, width in zip(z, spread, strict=True):
            normalized = (row - row.mean())/width
            x = np.lib.stride_tricks.sliding_window_view(normalized, lag)[:-1]
            y = normalized[lag:]
            coef = np.linalg.solve(x.T @ x + .2*np.eye(lag), x.T @ y)
            tail = normalized[-lag:].copy()
            for _ in range(3):
                tail = np.append(tail[1:], np.clip(tail @ coef, -4., 4.))
            predicted.append(row.mean() + width*tail[-1])
        bank[f"individual_ar_{lag}"] = np.asarray(predicted)
    return bank


def features(z, field):
    scale=scales(z)
    ref=np.median(z,axis=1)
    norm=(z-ref[:,None])/scale[:,None]
    feat=[*[(z[:,k]-z[:,-1])/scale for k in range(-6,0)], norm[:,-1],norm[:,-1]-norm[:,-4]]
    # Per-field summary is computed only from histories at the same prediction time.
    for values in (norm[:,-1],norm[:,-1]-norm[:,-3]):
        shared=np.empty(len(z))
        for group in np.unique(field):shared[field==group]=np.median(values[field==group])
        feat.append(shared)
    return np.column_stack([*feat,*[field==g for g in np.unique(field)]])


def forecast(z, field):
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    bank=calendar_bank(z,field)
    predictors=[];targets=[]
    for end in range(6,z.shape[1]-2):
        prefix=z[:,:end]
        predictors.append(features(prefix,field))
        targets.append((z[:,end+2]-prefix[:,-1])/scales(prefix))
    x=np.concatenate(predictors);y=np.concatenate(targets);q=features(z,field)
    methods={"ridge":Ridge(10.),"extra_trees":ExtraTreesRegressor(n_estimators=64,min_samples_leaf=8,n_jobs=1,random_state=72),
             "random_forest":RandomForestRegressor(n_estimators=48,min_samples_leaf=8,n_jobs=1,random_state=72),
             "gradient_absolute":HistGradientBoostingRegressor(loss="absolute_error",max_iter=45,max_leaf_nodes=9,min_samples_leaf=16,random_state=72)}
    for k in (8,24,64):
        methods[f"analog_{k}"]=KNeighborsRegressor(n_neighbors=min(k,len(x)),weights="distance",n_jobs=1)
    for name,model in methods.items():
        standardized=model.fit(x,y).predict(q)
        bank[name]=z[:,-1]+scales(z)*standardized
    for phase in ("pooled_oscillator","oscillator_innovation"):
        for residual in ("extra_trees","analog_24","gradient_absolute"):
            bank[f"blend_{phase}_{residual}"] = .5*(bank[phase]+bank[residual])
    # Explicit ablations contain one component apiece.
    return bank


if __name__=="__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        z, fields = raw["early"], raw["field"]
    cols={}
    for end in (11,13,15,16,19):
        bank=forecast(z[:,:end],fields)
        if "names" in cols and list(cols["names"])!=list(bank):raise ValueError("Method roster varies with historical length")
        cols["names"]=np.array(list(bank))
        cols[f"n{end}"]=np.column_stack(list(bank.values()))
    dest=io.BytesIO();np.savez_compressed(dest,**cols);sys.stdout.buffer.write(dest.getvalue())
