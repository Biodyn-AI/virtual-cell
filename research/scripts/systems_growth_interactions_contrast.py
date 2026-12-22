"""Post hoc 946 readout using only frozen forecasts, features and paired draws."""
from pathlib import Path
import json
import numpy as np
from scripts.systems_growth_surface_contrast import contrast, selected, checked

OUT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-growth-interactions')
PIN = 'a83f8ef9b36dac54a85405b84dab4d5d37b6a7e49e2596db3cac85ee3e95aade'


def exchange(features,forecast_change):
    """Distinguish local response shape, inferred donor distribution and refitting."""
    delta = abs(features[-1]-features[-2])
    same = (delta<1.e-8).all(axis=1)
    final = abs(forecast_change)
    return dict(wells=len(final),same_curve=int((delta[:,6:8]<1.e-8).all(1).sum()),
                same_median=int((delta[:,2]<1.e-8).sum()),same_block=int(same.sum()),
                same_block_final=float(np.median(final[same])) if same.any() else None,
                median_exchange=float(np.median(delta[:,2])),median_final=float(np.median(final)))


def main():
    report = json.loads(checked(OUT/'scores/summary.json',PIN).read_text())
    issued = json.loads(checked(OUT/'issued/issued.json',report['issued']).read_text())
    assert __debug__ and report['study']==issued['study']==946
    sites,panels = {},{}
    for panel,r in report['panels'].items():
        name = panel+'.npz'
        with np.load(checked(OUT/'scores'/name,report['files'][name])) as f:
            z = dict(f)
        panels[panel] = dict(direct=contrast(z,'visible946','hidden946'),
                              tree=contrast(z,'tree946','tree_unit946'),
                              swapped=contrast(z,'swapped946','unit946'),
                              leaders=selected(z,r['groups']))
    for site in ('FF','FG'):
        def path(name):
            return checked(OUT/'issued'/name,issued['files'][name])
        with np.load(path(site+'_held.npz')) as x, np.load(path(site+'.npz')) as y:
            np.testing.assert_array_equal(x['ids'],y['ids'])
            labels = y['names'].tolist()
            i,j = map(labels.index,('interactions946','swapped946'))
            sites[site] = exchange(x['features'],y['values'][:,i]-y['values'][:,j])
    with (OUT/'contrasts.json').open('x') as out:
        json.dump(dict(post_hoc=True,study=946,scores=PIN,panels=panels,exchange=sites),out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main()
