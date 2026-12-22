"""Transfer a published rate from growth-arrested human cells into a locally calibrated forecast."""
import io
import re
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def map_group(uniprot, symbols, accession_map, current_genes):
    tokens={re.sub(r'-\d+$','',x.strip().upper()) for x in str(uniprot).split(';') if x.strip()}
    matched={accession_map[t] for t in tokens if t in accession_map}
    named={x.strip().upper() for x in str(symbols).split(';')} & current_genes
    if len(matched)!=1 or named-matched:
        return None,False
    return matched.pop(),all(t in accession_map for t in tokens)


def retained_fraction(rates, labels, calibration):
    observed=np.clip(labels[calibration],.001,.999)
    if len(observed)==0 or not np.isfinite(observed).all() or not np.isfinite(rates[calibration]).all():
        raise ValueError('The growth offset requires finite local calibration proteins with an external rate')
    shift=float(np.median(-np.log(observed)/24-rates[calibration]))
    return np.exp(-24*np.maximum(0.,rates+shift)),shift


def issue(packet, convex_weights):
    with np.load(packet) as b:
        x,q,y,folds=b['oof'],b['query'],b['target'],b['folds']
        rates=np.r_[b['train_rates'],b['query_rates']];ids=b['ids'];base=b['fallback'].copy()
    n=len(x);calibration=np.flatnonzero(np.isfinite(rates[:n]));query=np.flatnonzero(np.isfinite(rates[n:]))
    if x.shape!=(len(y),10) or q.shape!=(len(ids),10) or min(len(calibration),len(query))<12:
        raise ValueError('Insufficient frozen physical overlap or an incomplete ten-component comparison')
    new_oof=np.full(n,np.nan);offsets=[]
    for k in range(3):
        test=calibration[folds[calibration]==k];fit=calibration[folds[calibration]!=k]
        curve,shift=retained_fraction(rates,y,fit)
        new_oof[test]=curve[test];offsets.append(shift)
    curve,shift=retained_fraction(rates,y,calibration)
    train=np.column_stack([x[calibration],new_oof[calibration]])
    future=np.column_stack([q[query],curve[n+query]])
    if not np.isfinite(train).all() or not np.isfinite(future).all():
        raise ValueError('Missing covered component')
    labels=y[calibration]
    with_source=convex_weights(train,labels,[1/3,1/6,1/6]+[1/24]*8)
    no_source=convex_weights(train[:,:10],labels,[1/3,1/6,1/6]+[1/21]*7)
    parts={
        'arrested_rate_stack':future@with_source,
        'arrested_rate_matched_ablation':future[:,:10]@no_source,
        'arrested_rate_calibrated':curve[n+query],
        'arrested_rate_unadjusted':np.exp(-24*rates[n+query]),
    }
    controls={
        'arrested_rate_ridge':make_pipeline(StandardScaler(),Ridge(alpha=10)),
        'arrested_rate_trees':ExtraTreesRegressor(n_estimators=128,min_samples_leaf=8,max_features=.8,random_state=42,n_jobs=1),
        'arrested_rate_boost':HistGradientBoostingRegressor(loss='absolute_error',max_iter=100,
                max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,random_state=42),
    }
    for name,model in controls.items():
        parts[name]=np.clip(model.fit(train,labels).predict(future),0.,1.)
    issued=np.tile(base[:,None],(1,len(parts)))
    issued[query]=np.column_stack(list(parts.values()))
    return dict(ids=ids,names=np.array(list(parts)),values=issued,local_rate_offset=shift,
                omitted_fold_offsets=offsets,covered_train=len(calibration),covered_query=len(query),
                weights=with_source,ablation_weights=no_source)


if __name__=='__main__':
    from repeat_turnover_source_stack import convex_weights
    bank=io.BytesIO()
    np.savez_compressed(bank,**issue(io.BytesIO(sys.stdin.buffer.read()),convex_weights))
    sys.stdout.buffer.write(bank.getvalue())
