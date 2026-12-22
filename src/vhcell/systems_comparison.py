"""Chromosome-paired comparisons for complete and partially observed molecular curves."""
import numpy as np


def group_losses(truth, forecasts, groups, roster):
    """Preserve gene-time weighting within studies, then pair by chromosome."""
    if (forecasts.ndim!=3 or forecasts.shape[1:]!=truth.shape or len(groups)!=len(truth)
            or not np.isfinite(forecasts).all() or not set(groups)<=set(roster)
            or len(set(roster))!=len(roster)):
        raise ValueError('Invalid or incomplete forecast')
    valid = np.isfinite(truth)
    blocks = [groups==label for label in roster]
    sums = np.stack([np.nansum(abs(forecasts[:,take]-np.where(valid[take],truth[take],np.nan)),
                               axis=(1,2)) for take in blocks])
    return sums, np.array([valid[take].sum() for take in blocks])


def diagnostics(truth, predicted):
    valid = np.isfinite(truth)
    observed, estimate = truth[valid], predicted[valid]
    if not len(observed) or not np.isfinite(estimate).all():
        raise ValueError('No valid paired observations')
    difference = estimate-observed
    correlation = None
    if np.ptp(estimate)>0 and np.ptp(observed)>0:
        correlation = float(np.corrcoef(estimate,observed)[0,1])
    return dict(observations=len(observed), mae=float(abs(difference).mean()),
                bias=float(difference.mean()), mse=float(np.mean(difference**2)),correlation=correlation)


def averages(losses, counts, weights):
    """Equal-study mean of observation means. Draws reuse the same chromosome weights."""
    result = np.zeros((len(weights), losses.shape[-1]))
    for totals, sizes in zip(losses,counts,strict=True):
        denominator = weights @ sizes
        if np.any(denominator<=0):
            raise ValueError('A chromosome draw contains no observations for a study')
        result += (weights @ totals)/denominator[:,None]
    return result/len(losses)


def compare(losses, counts, labels, nominee, competitors, draws=16384, seed=594):
    """Re-select the strongest eligible rival in every paired draw and omission."""
    if (len(labels)!=len(set(labels)) or len(labels)!=losses.shape[-1]
            or losses.shape[:2]!=counts.shape or counts.shape[1]<2):
        raise ValueError('Invalid chromosome loss table')
    position = {name:i for i,name in enumerate(labels)}
    width = counts.shape[1]
    samples = np.random.default_rng(seed).integers(width,size=(draws,width))
    multiplicities = np.zeros((draws,width))
    np.add.at(multiplicities, (np.arange(draws)[:,None],samples), 1)
    weights = np.vstack((np.ones(width),1-np.eye(width),multiplicities))
    scores = averages(losses,counts,weights)
    chosen = scores[:,position[nominee]]
    comparisons = []
    for group,names in competitors.items():
        if not names or nominee in names or len(set(names))!=len(names):
            raise ValueError('Invalid competitor list')
        indices = [position[k] for k in names]
        best = scores[:,indices[0]] if len(indices)==1 else scores[:,indices].min(1)
        winner = names[int(np.argmin(scores[0,indices]))]
        gain = best-chosen
        pct = np.divide(100*gain,best,out=np.full_like(gain,np.nan),where=best>0)
        row = dict(model=nominee,comparison=group,rivals=len(names),winner=winner,
                   loss=float(chosen[0]),rival_loss=float(best[0]),gain=float(gain[0]),
                   gain_pct=float(pct[0]) if best[0]>0 else None,draws=draws,
                   omissions=gain[1:1+width].tolist(), undefined=int((best[-draws:]==0).sum()))
        for suffix, vector in (('',gain),('_pct',pct)):
            sample = vector[-draws:]
            for level,q in (('95',.025),('97_5',.0125)):
                low,high = (np.quantile(sample,[q,1-q]).tolist()
                            if np.isfinite(sample).all() else (None,None))
                row['lower'+suffix+'_'+level] = low
                row['upper'+suffix+'_'+level] = high
        comparisons.append(row)
    return comparisons
