"""Development comparison for a learned periodic correction to the p53 forecast."""
import io
import sys
import numpy as np
from repeat_p53_feedback import features,harmonic,scales


def feature_sets(z,field):
    # Every amplitude is expressed in the current early window's native-nucleus intensity range.
    width=scales(z);center=np.median(z,axis=1)
    normalized=(z-center[:,None])/width[:,None]
    basic=features(z,field)
    recent=normalized[:,-6:]
    d=np.diff(recent,axis=1)
    extra=[np.mean(d,axis=1),np.median(d,axis=1),np.median(abs(d),axis=1),
           d[:,-1]-d[:,-2],d[:,-2]-d[:,-3],recent.max(axis=1)-recent[:,-1],
           recent[:,-1]-recent.min(axis=1),np.argmax(recent,axis=1),np.argmin(recent,axis=1),
           np.mean(normalized[:,:3],axis=1),np.mean(normalized[:,-3:],axis=1)]
    shape=np.column_stack([basic,*extra])
    phase=[]
    # Penalized harmonic projections let a learned response attenuate spurious periodicity.
    for period in (6,8,10):
        forecast,error=harmonic(normalized,period,.9,.3)
        phase.extend([forecast-normalized[:,-1],np.sqrt(error)])
    return dict(basic=basic,shape=shape,phase=np.column_stack([shape,*phase]))


def fit(z,field):
    from sklearn.ensemble import HistGradientBoostingRegressor
    designs={k:[] for k in ("basic","shape","phase")}
    target=[]
    for end in range(6,z.shape[1]-2):
        prefix=z[:,:end];width=scales(prefix)
        for k,matrix in feature_sets(prefix,field).items():designs[k].append(matrix)
        target.append((z[:,end+2]-prefix[:,-1])/width)
    query=feature_sets(z,field);target=np.concatenate(target);out={}
    for k,parts in designs.items():
        design=np.concatenate(parts)
        for loss in ("absolute_error","squared_error"):
            for leaves in (5,9):
                model=HistGradientBoostingRegressor(loss=loss,max_iter=45,max_leaf_nodes=leaves,
                  min_samples_leaf=16,random_state=72)
                fitted=model.fit(design,target).predict(query[k])
                out[f"{k}_{loss}_{leaves}"]=z[:,-1]+scales(z)*fitted
    return out


if __name__=="__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as archive:
        z,field=archive["early"],archive["field"]
    fields={}
    for end in (11,13,15,16,19):
        fitted=fit(z[:,:end],field)
        fields[f"n{end}"]=np.column_stack(list(fitted.values()))
    dest=io.BytesIO();np.savez_compressed(dest,names=np.array(list(fitted)),**fields);sys.stdout.buffer.write(dest.getvalue())
