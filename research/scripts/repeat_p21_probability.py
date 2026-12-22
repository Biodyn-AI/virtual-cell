"""Fit and score six-hour p21 probability forecasts on historical optical panels."""
import io
import json
import sys

import numpy as np

from repeat_p53_feedback import features,scales


LEVELS=np.arange(1,10,dtype=float)/10
NOMINEE='mechanistic_dispersion/blend_driven'
ABLATIONS=('public_empirical/blend_driven','mechanistic_dispersion/blend_no_p53',
           'mechanistic_dispersion/blend_flat','chronos3_both/native','conditional/native')


def centered(q):
    if q.ndim!=2 or q.shape[1]!=9 or not np.isfinite(q).all() or np.any(np.diff(q,axis=1)<-1e-8):
        raise ValueError('Nine finite nondecreasing native deciles are required')
    return q-q[:,4,None]


def state_deciles(values,weights):
    if np.any(weights<0) or not np.allclose(weights.sum(1),1.,rtol=0.,atol=1e-8):
        raise ValueError('Invalid earlier state weights')
    out=[]
    for row,w in zip(values,weights,strict=True):
        idx=np.argsort(row);ok=w[idx]>0;w=w[idx][ok]
        out.append(np.interp(LEVELS,np.cumsum(w)-w/2,row[idx][ok]))
    return np.asarray(out)


def conditional_quantiles(z,up,field):
    from sklearn.ensemble import HistGradientBoostingRegressor
    def design(p,d):
        width=np.ptp(d,axis=1)
        scaled=np.divide(d-d.min(1)[:,None],width[:,None],out=np.zeros_like(d),where=width[:,None]>0)
        return np.column_stack([features(p,field),scaled[:,-6:],scaled[:,-1]-scaled[:,-3],scaled.mean(1),
                                scaled[:,-3:].mean(1),d[:,-1]/np.maximum(scales(d),1e-8)])
    x=[];y=[]
    for n in range(6,z.shape[1]-5):
        prefix=z[:,:n];x.append(design(prefix,up[:,:n]))
        y.append((z[:,n+5]-prefix[:,-1])/scales(prefix))
    fit=np.concatenate(x);targets=np.concatenate(y);query=design(z,up);predictions=[]
    for level in LEVELS:
        model=HistGradientBoostingRegressor(loss='quantile',quantile=level,max_iter=65,max_leaf_nodes=15,min_samples_leaf=20,random_state=82)
        predictions.append(model.fit(fit,targets).predict(query))
    raw=z[:,-1,None]+scales(z)[:,None]*np.column_stack(predictions)
    return np.sort(raw,axis=1),int(np.sum(np.diff(raw,axis=1)<0))


def issue(packet):
    with np.load(packet) as b:
        z=b['early'];up=b['upstream'];field=b['field'];points=b['points'];names=b['names'];ids=b['ids']
        state=state_deciles(b['states'],b['weights'])
        public={k:b[k] for k in ('chronos2_p21','chronos2_both','chronos3_p21','chronos3_both')}
    if z.shape!=(len(ids),16) or up.shape!=z.shape or points.shape!=(len(ids),143):
        raise ValueError('Different biological cohort or forecast roster')
    width=scales(z);changes=(z[:,6:]-z[:,:-6])/width[:,None]
    pooled=width[:,None]*np.quantile(changes,LEVELS)[None,:]
    individual=width[:,None]*np.quantile(changes,LEVELS,axis=1).T
    learned,crossings=conditional_quantiles(z,up,field)
    rearranged={k+'_rearranged':np.sort(q,axis=1) for k,q in public.items()}
    shape={k:centered(rearranged[k+'_rearranged']) for k in public}
    shape.update(pooled=centered(pooled),individual=centered(individual),sheng=centered(state),conditional=centered(learned))
    shape['public_empirical']=(shape['chronos3_both']+shape['pooled'])/2
    shape['mechanistic_dispersion']=shape['chronos3_both']/2+(shape['pooled']+shape['sheng'])/4
    return dict(ids=ids,names=names,points=points,width=width,shape_names=np.array(list(shape)),shapes=np.stack(list(shape.values())),
                direct_names=np.array([*public,*rearranged,'conditional']),direct=np.stack([*public.values(),*rearranged.values(),learned]),
                original_crossing_counts=np.array([np.sum(np.diff(q,axis=1)<0) for q in public.values()]),
                conditional_crossing_count_before_sort=crossings)


def pinball(target,q):
    delta=target[:,None]-q
    return np.maximum(LEVELS*delta,(LEVELS-1)*delta).mean(1)


def score(packet):
    with np.load(packet) as b:
        keep=b['observed'];target=b['target'][keep];width=b['width'][keep]
        names=b['names'].tolist();points=b['points'][keep];direct=b['direct'][:,keep]
        direct_names=b['direct_names'].tolist();shapes=b['shapes'][:,keep];shape_names=b['shape_names'].tolist()
    if not np.isfinite(target).all():raise ValueError('Incomplete selected historical target')
    forecasts=[k+'/native' for k in direct_names]+[k+'/'+n for k in shape_names for n in names]
    error=np.empty((len(target),len(forecasts)));metrics={}
    def measure(position,q):
        loss=pinball(target,q);error[:,position]=loss/width
        metrics[forecasts[position]]=dict(raw_pinball=float(loss.mean()),normalized_pinball=float(error[:,position].mean()),
            coverage80=float(((target>=q[:,0])&(target<=q[:,-1])).mean()),
            width80=float((q[:,-1]-q[:,0]).mean()),normalized_width80=float(((q[:,-1]-q[:,0])/width).mean()),
            fraction_at_or_below=np.mean(target[:,None]<=q,axis=0).tolist())
    for j,q in enumerate(direct):measure(j,q)
    j=len(direct)
    for curve in shapes:
        for loc in points.T:
            measure(j,loc[:,None]+curve);j+=1
    who=forecasts.index(NOMINEE);others=np.flatnonzero(np.arange(j)!=who);means=error.mean(0);best=others[means[others].argmin()]
    # The acquisition has one preparation. Resample only the measured nuclei.
    rng=np.random.default_rng(820614);samples=[];pairs=[forecasts.index(k) for k in ABLATIONS]
    for _ in range(32):
        counts=rng.multinomial(len(target),np.full(len(target),1/len(target)),size=64)
        losses=counts@error/len(target)
        samples.append(np.column_stack([losses[:,others].min(1)-losses[:,who],losses[:,pairs]-losses[:,who,None]]))
    intervals=np.quantile(np.vstack(samples),[.025,.975],axis=0).T
    paired={n:dict(improvement=float(means[k]-means[who]),cell_ci95=interval.tolist()) for n,k,interval in
            zip(('strongest_reselected',*ABLATIONS),(best,*pairs),intervals,strict=True)}
    return dict(issued=len(keep),observed=len(target),methods=j,nominee=NOMINEE,
                rank=1+int(np.sum(means<means[who]-1e-12)),strongest=forecasts[best],metrics=metrics,paired=paired,
                levels=LEVELS.tolist(),cell_draws=2048,preparations=1,between_preparation_interval=None)


if __name__=='__main__':
    buf=io.BytesIO(sys.stdin.buffer.read())
    if sys.argv[1]=='issue':
        stream=io.BytesIO();np.savez_compressed(stream,**issue(buf));sys.stdout.buffer.write(stream.getvalue())
    else:print(json.dumps(score(buf),allow_nan=False))
