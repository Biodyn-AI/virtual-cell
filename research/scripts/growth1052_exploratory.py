"""After seeing the SRI leader, contrast every new individual with both 1046 baselines."""
import json
import sys
import numpy as np
from scripts import growth1052_score as spec


def contrast(short,long,mae,nd,candidate,reference):
    gains = short[:,reference]-short[:,candidate]
    fixed = long[:,reference]-long[:,candidate]
    loss = mae+short[0,reference]
    return dict(candidate=mae+short[0,candidate],reference=loss,percentage=100.*gains[0]/loss,
                fixed_ci=spec.old.stats(fixed),**spec.describe(gains,nd))


def other_field(choices,prior,i,nd):
    """Keep the original nominee, every other control and all mixtures, including those with i."""
    best = np.delete(choices,i,axis=1).min(1)
    return {name:spec.describe(np.minimum(best,prior[:,j])-choices[:,i],nd)
            for j,name in enumerate(('all','matched'))}


def main(pin):
    ledger = spec.OUT/'summary.json'
    assert spec.base.digest(ledger)==pin
    scores = json.loads(ledger.read_text())
    panels = {}
    for key,panel in scores['panels'].items():
        path = spec.OUT/(key+'.npz')
        assert spec.base.digest(path)==scores['files'][path.name]
        with np.load(path) as bank:
            short = bank['gains'][:,len(spec.FIELDS):]
            long = bank['fixed_draws']
            individual = np.column_stack([bank['sampled'][:,:9],bank['sampled'][:,45:-1]])
            choices = np.column_stack([bank['sampled'][:,:45],bank['sampled'][:,-1]])
            prior = bank['gains'][:,2:4]+choices[:,[-1]]
            assert bank['groups'][5:].tolist()==spec.FIXED
        nd = 1+panel['omissions']
        rows = {}
        rows['reselected'] = {}
        for i,name in enumerate(spec.FIXED[:9]):
            rows['reselected'][name] = other_field(choices,prior,i,nd)
            for j,key2 in enumerate(('all','matched')):
                direct = np.column_stack([choices,prior[:,j]])
                direct[:,i] = np.inf
                g = direct.min(1)-choices[:,i]
                record = rows['reselected'][name][key2]
                np.testing.assert_allclose(record['gain'],g[0])
                assert record['negative']==(g[1:nd]<=0.).sum()
                np.testing.assert_allclose(record['ci']['0.975'],np.percentile(g[nd:],[1.25,98.75]))
        for reference in ('attention1046','start1046'):
            rows[reference] = {}
            k = spec.FIXED.index(reference)
            for i,name in enumerate(spec.FIXED[:9]):
                r = contrast(short,long,panel['mae'],nd,i,k)
                direct = individual[:,k]-individual[:,i]
                np.testing.assert_allclose(short[:,k]-short[:,i],direct,rtol=0.,atol=2.e-10)
                assert (direct[1:nd]<=0.).sum()==r['negative']
                rows[reference][name] = r
        panels[key] = rows
    spec.src.write(spec.OUT/'exploratory.json',dict(study=1052,score=pin,posthoc=True,panels=panels))


if __name__=='__main__':
    main(*sys.argv[1:])
