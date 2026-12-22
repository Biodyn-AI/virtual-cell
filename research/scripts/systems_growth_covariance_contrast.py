"""956. Model-implied improvements from conditioning and signed paired contrasts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scripts.systems_growth_surface_contrast import contrast, selected, checked
from scripts.systems_growth_recovery_verify import original

OUT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-growth-covariance')
PIN = '69d7708f885992fc8a2c9afa20351af7ae635f389cc3eb6568a20210f17d20ee'


def changes(features,count,moved):
    """Marginal, center-conditioned and grid-conditioned variances are nested."""
    eligible = count>=3
    unconditional,center,full = features[[2,1,4]][:,eligible,5]**2
    assert (full>0.).all() and (full<=center+1.e-9).all() and (center<=unconditional+1.e-9).all()
    raw = features[-1,:,4]-features[1,:,4]
    assert (features[:,~eligible]==0).all()
    def med(x):
        return float(np.median(x)) if len(x) else None
    return dict(wells=len(count),eligible=int(eligible.sum()),variance_gain=med(100*(1.-full/center)),
                center_gain=med(100*(1.-center/unconditional)),raw=med(abs(raw[eligible])),
                final=med(abs(moved[eligible])),fallback=med(abs(moved[~eligible])))


def main():
    report = json.loads(checked(OUT/'scores/summary.json',PIN).read_text())
    issued = json.loads(checked(OUT/'issued/issued.json',report['issued']).read_text())
    assert __debug__ and report['study']==issued['study']==956
    panels = {}
    for site in ('FF','FG'):
        def path(key):
            return checked(OUT/'issued'/key,issued['files'][key])
        roster = pd.read_csv(original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        single = roster.groupby('pair').line.transform('nunique').to_numpy()==1
        with np.load(path(site+'_held.npz')) as x, np.load(path(site+'.npz')) as y:
            np.testing.assert_array_equal(x['ids'],roster.center)
            np.testing.assert_array_equal(y['ids'],roster.center)
            bank,count = x['features'],x['donors']
            names = y['names'].tolist()
            i,j = map(names.index,('covariance956','conditional956'))
            diff = y['values'][:,i]-y['values'][:,j]
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            name = key+'.npz'
            r = report['panels'][key]
            keep = {'single':single,'multiple':~single}.get(view,np.ones(len(count),bool))
            assert r['wells']==keep.sum()
            with np.load(checked(OUT/'scores'/name,report['files'][name])) as f:
                z = dict(f)
            panels[key] = dict(neural=contrast(z,'visible956','hidden956'),
                    tree=contrast(z,'tree956','tree_middle956'),
                    basis=contrast(z,'conditional956','middle956'),
                    center=contrast(z,'conditional956','independent956'),
                    leaders=selected(z,r['groups']),change=changes(bank[:,keep],count[keep],diff[keep]))
    with (OUT/'contrasts.json').open('x') as out:
        json.dump(dict(post_hoc=True,study=956,scores=PIN,panels=panels),out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main()
