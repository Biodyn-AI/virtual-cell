"""One common pointwise starting formula with a frozen full neural update."""
from pathlib import Path
import json
import numpy as np
from scripts import growth1052 as prev
from scripts import growth1039 as archive

base = prev.base
OUT = prev.OUT.with_name('2026-12-21-growth-1057')
PLAN = Path('docs/growth1057_plan.md')
PRIOR = 'e7415c465a759391499581400c2352c664b31cfea35e4c9556b215178779f5e6'
PINS = dict(issued=PRIOR,graph=prev.PRIOR,coverage=archive.PINS['coverage'])
NAMES = [k+'1057' for k in ('plain','low','linear','uncorrected','linked',
                             'action','augmented','shrunk','rotated','uniform')]
write = archive.write


def compose(components,singles,raw,reference):
    """Operate only across columns of the same query. There is no fitted parameter."""
    plain = components.mean(1)
    first,second = singles.T
    lesser = np.minimum(first,second)
    action = np.where(lesser<0.,lesser,first.clip(max=100.)*second.clip(max=100.)/100.)
    update = raw[:,7]-raw[:,0]
    rotated = raw[:,2]-raw[:,0]
    return np.column_stack([plain,components+update[:,None],reference+update,action,
          action+update,plain+.35*update,plain+rotated,plain+update])


def incremental(panels):
    return {view:all(r['negative']==0 and r['fixed_ci']['0.975'][0]>0
           for r in (panels[s+'_'+view]['groups']['plain1057'] for s in ('FF','FG')))
            for view in ('date','single','multiple')}


def prior_columns(site,ids):
    pin = Path('results/growth1052_issued.json')
    assert base.digest(pin)==PRIOR
    path = prev.OUT/'issued'/(site+'.npz')
    assert base.digest(path)==json.loads(pin.read_text())['files'][path.name]
    with np.load(path) as old:
        np.testing.assert_array_equal(old['ids'],ids)
        p = dict(zip(old['names'],old['values'].T,strict=True))
    a = prev.packet(site,'held')
    np.testing.assert_array_equal(ids,a['ids'])
    assert a['names'].tolist()==prev.prev.NAMES
    mix = .5*(p['unshrunk1052']+p['mean1052'])
    return np.column_stack([p['robust1052'],p['unshrunk1052'],a['values'][:,-1],mix])


def issue():
    assert __debug__ and PLAN.exists()
    folder = OUT/'issued'
    folder.mkdir()
    details = {}
    assert prev.prev.MODES[0]=='hidden' and prev.prev.MODES[-1]=='full'
    assert prev.prev.MODES[2]=='permuted'
    for site in ('FF','FG'):
        ids = base.roster(site,'held').center.to_numpy()
        with archive.archived('coverage',site+'.npz') as c:
            np.testing.assert_array_equal(c['ids'],ids)
            components = c['values'][:,[c['names'].tolist().index(k)
                            for k in ('low979','linear979','uncorrected979')]]
        h = prev.packet(site,'held')
        np.testing.assert_array_equal(h['ids'],ids)
        # Invert the 1046 asinh coding for the middle single-agent readings
        # and the linked reference level. These are all visible inputs.
        query = h['query']
        singles = 100.-25.*np.sinh(query[:,[1,4]])
        linked = 100.-25.*np.sinh(query[:,10])
        values = compose(components,singles,h['raw'],linked)
        assert np.isfinite(values).all() and values.shape==(len(ids),10)
        np.testing.assert_allclose(values[:,5],linked+15.*np.sinh(query[:,9]),rtol=0.,atol=1.e-10)
        # Prove every forecast is invariant to splitting a panel into singleton queries.
        alone = np.vstack([compose(*[x[i:i+1] for x in (components,singles,h['raw'],linked)])
                             for i in range(len(ids))])
        np.testing.assert_array_equal(values,alone)
        history = prior_columns(site,ids)
        prior_start = h['values'][:,0]
        np.testing.assert_allclose(values[:,-1]-values[:,0],history[:,1]-prior_start,
                                  atol=1.e-10,rtol=0.)
        np.savez(folder/(site+'.npz'),ids=ids,values=values,names=NAMES,history=history)
        details[site] = dict(queries=len(ids),singleton_exact=True,
                             change=float(np.mean(abs(values[:,0]-prior_start))))
        print(site,details[site])
    files = {f.name:base.digest(f) for f in folder.glob('*.npz')}
    write(folder/'issued.json',dict(study=1057,plan=base.digest(PLAN),inputs=PINS,
            lock=base.digest(OUT/'frozen.sha256'),files=files,names=NAMES,sites=details))


if __name__=='__main__':
    issue()
