"""979. Condition two historical growth estimators on exact donor-line support."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scripts import systems_growth_consensus as primary
from scripts import systems_growth_consensus_linked_score as prior
from scripts import systems_growth_geometry as grid

base = prior.base
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-coverage'
PLAN = '56163382853506cc970264ab92e48ae9124763f75581acc67112914d697520ef'
PARENT = 'ab178f7548f7f79f700df67eb903baef5ecf2ba7d058c6875e8e9eb7126694b4'
NAMES = ['low979','high979','reverse979','linear979','smooth979','linked979',
         'uncorrected979','no_ordered979','coverage979']


def support(history,queries):
    def address(frame):
        flip = frame['first'].astype(str)>frame.second.astype(str)
        a,b = frame.dose_a,frame.dose_b
        return pd.MultiIndex.from_arrays([frame.pair,a.where(~flip,b),b.where(~flip,a)])
    donors = pd.Series(history.line.to_numpy(),index=address(history))
    counts = donors.groupby(level=[0,1,2]).nunique()
    return counts.reindex(address(queries),fill_value=0).to_numpy(),history.line.nunique()


def compose(total,n,geo,ordered,pool,standard,linked):
    assert total>1 and ((n>=0)&(n<=total)).all()
    choose = 9*(total-n)<=total-1
    def branches(changes):
        net,no_context,no_experts = changes.T
        return .75*geo+.25*ordered+.5*no_experts,.5*(net+pool+no_context)
    low,high = branches(standard)
    other_low,other_high = branches(linked)
    smooth = np.maximum(0.,1.-np.sqrt((total-n)/(total-1.)))
    return np.column_stack([low,high,np.where(choose,low,high),
                            low+(high-low)*n/total,low+(high-low)*smooth,
                            np.where(choose,other_high,other_low),
                            np.where(choose,high-.5*standard[:,1],low-.5*standard[:,2]),
                            np.where(choose,high,low+.25*(geo-ordered)),
                            np.where(choose,high,low)])


def movements(root):
    # Both files are authenticated in prior.load. Ignore the earlier roster-level start.
    with np.load(root/'issued/training.npz') as z:
        delta = z['features'][-15147:]@z['beta'][[1,2]].T
        return np.column_stack([z['pred'][-15147:,1],delta])


def issue():
    assert __debug__ and base.digest(Path('docs/systems_growth_coverage_plan.md'))==PLAN
    banks = prior.load(PARENT)
    histories = base.release('nci_unmeasured_issued',base.ROSTER,manifest='release.sha256')
    sources = primary.archives()
    fit,linked = movements(primary.OUT),movements(prior.src.OUT)
    dest = OUT/'issued'
    dest.mkdir()
    files,counts = {},{}
    offset = 0
    for site in ('FF','FG'):
        rows,labels,p = banks[site]
        def column(name):
            return p[:,labels.index(name)]
        def signed(study,suffix):
            folder,hashes = sources[study]
            key = site+suffix+'.npz'
            assert base.digest(folder/key)==hashes[key]
            return np.load(folder/key)
        frame = pd.read_pickle(histories(site+'_masked.pkl')).set_index('center')
        queries = frame.loc[rows.center]
        assert queries.response.isna().all() and queries.newplate.all()
        with signed(968,'_held') as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            history = frame.loc[z['support']]
            assert not history.newplate.any()
            n,total = support(history,queries)
            np.testing.assert_array_equal(n,z['donors'])
        # 897 and 906 inherit recovery additively. Subtract the network with
        # communication once from 951, restoring the corresponding disconnected fit.
        geo = column('geometry951')-column('recovery')+column('disconnected_blend')
        np.testing.assert_allclose(column('recovery'),.5*(column('anchor')+column('communicating')))
        with signed(951,'') as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            shown,hidden = z['activation'][-1]
        prev = column('susceptibility897')
        corrections = ((column('no_noise897')-column('recovery'))+(prev-column('recovery'))
                       +(column('raw906')-prev)+(shown-hidden))
        reference = .5*(column('anchor')+column('disconnected')+corrections)
        np.testing.assert_allclose(reference,geo,atol=1.e-10,rtol=0.)
        j = slice(offset,offset+len(rows))
        offset += len(rows)
        np.testing.assert_array_equal(fit[j,0],column('grid974'))
        np.testing.assert_array_equal(linked[j,0],column('grid974L'))
        pool = .5*(column('pair891')+column('pool933'))
        values = compose(total,n,geo,column('old231.dose_ordered'),pool,fit[j],linked[j])
        assert np.isfinite(values).all()
        prior.unique(np.column_stack([p,values]))
        name = site+'.npz'
        np.savez(dest/name,ids=rows.center.to_numpy(),names=NAMES,values=values,
                 donors=n,total=total,adjusted=geo)
        files[name] = base.digest(dest/name)
        counts[site] = dict(lines=int(total),used_high=int((9*(total-n)<=total-1).sum()))
        print(site,counts[site],flush=True)
    assert offset==len(fit)
    record = dict(study=979,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                  history=grid.HISTORY,counts=counts,numpy=np.__version__)
    path = dest/'issued.json'
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(base.digest(path),flush=True)


if __name__=='__main__':
    issue()
