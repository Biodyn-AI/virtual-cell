"""Change only the sampling law in the strict 1087 direct neural forecast."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import growth1087 as original
from scripts.growth1087 import checked,digest,lock,write

ROOT = original.base.ROOT/'analyses/2026-12-22-growth-1087'
PARENT = 'f700df64d7d03625c5cf178520839888e707c935c1db6def130a53f8cc75e7fa'
PLAN = Path('docs/growth1101_plan.md')
NAMES = ['equal_strata','quarter','sham','root_rarity','average','balanced']
FITS = NAMES[:4]+NAMES[-1:]


def schedule(frame,fold):
    """Keep row weights equal within a pair even in the permutation control."""
    by = frame.groupby(['site','pair'],sort=True)
    index = by.ngroup().to_numpy()
    keys = by.size()
    count = keys.to_numpy()
    site = keys.index.get_level_values(0).to_numpy()
    group = np.digitize(count,[2,20])
    weights = np.zeros((len(count),3))
    rng = np.random.default_rng(1101+fold)
    for k in sorted(set(site)):
        keep = site==k
        tier = group[keep]
        sizes = np.bincount(tier,minlength=3)
        assert np.all(sizes>0)
        weights[keep,0] = 1./(3*sizes[tier])
        weights[keep,1] = 1./(3*sizes[rng.permutation(tier)])
        mass = 1./np.sqrt(count[keep])
        weights[keep,2] = mass/mass.sum()
    stratified,sham,continuous = (weights[index]/count[index,None]/len(set(site))).T
    uniform = original.balance(frame)
    result = np.column_stack([stratified,.25*stratified+.75*uniform,.5*(sham+uniform),
                              continuous,.5*(stratified+uniform)])
    np.testing.assert_allclose(result.sum(0),1.,atol=1.e-10,rtol=0.)
    return result,group[index]


def assemble(p,direct):
    return np.column_stack([p[:,:4],(p[:,0]+direct)/2,p[:,4]])


def inputs():
    parent = json.loads(checked(ROOT/'issued.json',PARENT).read_text())
    lock(ROOT,'issue',parent['lock'])
    h,q,_ = original.read()
    with np.load(checked(ROOT/'predictions.npz',parent['files']['predictions.npz'])) as f:
        np.testing.assert_array_equal(f['development'],h.center)
        np.testing.assert_array_equal(f['ids'],q.center)
        assert parent['names'][1]=='direct'
        return h,q,f['folds'],f['oof'][:,1],f['values'][:,1]


def issue(root,pin):
    original.torch.set_num_threads(1)
    lock(root,'issue',pin)
    h,q,folds,dev,direct = inputs()
    np.testing.assert_array_equal(original.partition(h)[0],folds)
    x,z = [original.features(r[original.SINGLES].to_numpy(dtype=float)) for r in (h,q)]
    y = h.response.to_numpy(float)
    folder = root/'models'
    folder.mkdir()
    for name in FITS:
        (folder/name).mkdir()
    oof = np.zeros((len(h),len(FITS)))
    estimates,stats = [],[]
    for k in range(3):
        a,b = folds!=k,folds==k
        assert set(h.pair[a]).isdisjoint(h.pair[b])
        weights,group = schedule(h[a],k)
        source = h[a].groupby(['site','pair']).ngroup().to_numpy()
        masses = np.array([np.bincount(source,weights=col) for col in weights.T])
        stats.append(dict(counts=np.bincount(group).tolist(),pairs=np.bincount(group[np.unique(source,return_index=True)[1]]).tolist(),
                          effective_pairs=(1./np.sum(masses**2,axis=1)).tolist()))
        predictions = []
        test = np.vstack([x[b],z])
        for j,arm in enumerate(FITS):
            estimate = original.neural(x[a],y[a],weights[:,j],test,k,False,folder/arm)
            predictions.append(estimate)
            print(k,arm,flush=True)
        forecast = np.column_stack(predictions)
        oof[b] = forecast[:-len(q)]
        estimates.append(forecast[-len(q):])
        np.savez_compressed(folder/f'fold{k}.npz',weights=weights,group=group,forecast=forecast)
    values = assemble(np.mean(estimates,0),direct)
    assert values.shape==(15147,6) and np.isfinite(values).all() and values.min()>=-100 and values.max()<=200
    np.savez_compressed(root/'predictions.npz',ids=q.center.to_numpy(),values=values,
                        development=h.center.to_numpy(),oof=assemble(oof,dev))
    files = {str(f.relative_to(root)):digest(f) for f in sorted(root.rglob('*.npz'))}
    write(root/'issued.json',dict(study=1101,parent=PARENT,plan=digest(PLAN),lock=pin,names=NAMES,
                                  fits=FITS,stats=stats,files=files))


if __name__=='__main__':
    issue(Path(sys.argv[1]),sys.argv[2])
