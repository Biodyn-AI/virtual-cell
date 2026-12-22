"""Evaluate three-dose biological repeat forecasts using physical sampling units."""

import numpy as np


def score_serial_curves(truth, forecasts, names, nominee, curves, cells, drugs, dates,
                        draws=16384, seed=8101):
    values=np.asarray(forecasts, float)
    truth=np.asarray(truth, float)
    n=len(truth)
    if (values.shape!=(n,len(names)) or len(set(names))!=len(names) or n==0
            or not np.isfinite(values).all() or not np.isfinite(truth).all()):
        raise ValueError("Expected complete ordered forecast and measurement vectors")
    index=names.index(nominee)
    order=np.argsort(curves,kind="stable")
    _,counts=np.unique(np.asarray(curves)[order],return_counts=True)
    if not np.all(counts==3):
        raise ValueError("Expected three concentrations per curve")
    def unit_labels(labels):
        grouped=np.asarray(labels)[order].reshape(-1,3)
        if not (grouped==grouped[:,:1]).all():
            raise ValueError("Three-dose profiles must share one physical sampling unit")
        return grouped[:,0]

    cell,drug,date=map(unit_labels,(cells,drugs,dates))
    loss=np.abs(values-truth[:,None])[order].reshape(-1,3,len(names)).mean(axis=1)
    family,fi=np.unique(cell,return_inverse=True)
    compounds,di=np.unique(drug,return_inverse=True)
    physical_dates,ti=np.unique(date,return_inverse=True)
    groups=[np.flatnonzero(fi==j) for j in range(len(family))]
    mean=np.stack([loss[g].mean(axis=0) for g in groups]).mean(axis=0)

    rng=np.random.default_rng(seed)
    def weights(count):
        return rng.multinomial(count,np.full(count,1/count),draws)
    fw,dw,tw=map(weights,(len(family),len(compounds),len(physical_dates)))
    crossed=np.zeros((draws,len(names)))
    total=np.zeros(draws)
    for i,group in enumerate(groups):
        # Each copy of a drug or date multiplies that curve's frequency.
        # Renormalizing within cell lines preserves the original estimand.
        weight=dw[:,di[group]]*tw[:,ti[group]]
        mass=weight.sum(axis=1)
        crossed+=(weight@loss[group])*(fw[:,i]/np.maximum(mass,1))[:,None]
        total+=fw[:,i]*(mass>0)
    valid=total>0
    crossed=crossed[valid]/total[valid,None]
    gains=crossed-crossed[:,[index]]
    interval=np.quantile(gains,[.025,.975],axis=0).T.tolist()
    others=np.arange(len(names))!=index
    best=float(mean[others].min())
    # A conditional bounded-difference sensitivity over cell lines. It does
    # not treat repeated drugs or plan dates as independent experiments.
    gaps=abs(values-values[:,[index]])[order].reshape(-1,3,len(names)).mean(axis=1)
    widths=2*np.stack([gaps[g].mean(axis=0) for g in groups])
    alpha=.05/(81*82)
    lower=mean-mean[index]-np.linalg.norm(widths,axis=0)*np.sqrt(np.log(1/alpha)/2)/len(family)
    rows={name:dict(mae=float(mean[j]),rank=1+int(np.sum(mean<mean[j])),
              gain_over_nominee=float(mean[j]-mean[index]),crossed_95=interval[j],
              cell_conditional_lower=float(lower[j])) for j,name in enumerate(names)}
    sensitivity={}
    for day in physical_dates:
        left=[g[date[g]!=day] for g in groups]
        represented=[loss[g].mean(axis=0) for g in left if len(g)]
        if represented:
            avg=np.mean(represented,axis=0)
            sensitivity[str(day)]=dict(best=names[np.argmin(avg)],gain=float(avg[others].min()-avg[index]))
    return dict(rows=n,curves=len(loss),cell_lines=len(family),drugs=len(compounds),dates=len(physical_dates),
                draws=draws,valid_crossed=int(valid.sum()),seed=seed,cell_conditional_alpha=alpha,methods=rows,
                strongest=dict(observed=best-float(mean[index]),best=[names[j] for j in np.flatnonzero(others&(mean==best))],
                  crossed_95=np.quantile(gains[:,others].min(axis=1),[.025,.975]).tolist(),
                  cell_conditional_lower=float(lower[others].min())),leave_date_out=sensitivity)
