"""940 supplemental. Decompose each fixed margin by same-day agent coverage."""
import json
import sys
import numpy as np
import pandas as pd

from scripts import systems_growth_transfer_score as scorer
from scripts.systems_growth_surface_contrast import contrast, selected, checked
from scripts.systems_growth_recovery_verify import sampling, original, near

OUT = scorer.src.OUT
CHECKS = ('anchor','independent940','static940','shifted940','previous_winner')


def matched(train,test):
    def keys(rows):
        return pd.MultiIndex.from_arrays([rows.line.to_numpy().repeat(2),rows.date.to_numpy().repeat(2),
              rows[['first','second']].astype(str).to_numpy().ravel(),rows[['dose_a','dose_b']].to_numpy().ravel()])
    return keys(test).isin(keys(train)).reshape(len(test),2).sum(1)


def decompose(w,difference,coverage):
    return np.stack([w@(difference*(coverage[:,None]==i)) for i in range(3)],axis=1)


def breakdown(site,bank,groups,packet):
    rows,labels,pred = bank
    frame = pd.read_pickle(original('nci_unmeasured_issued',site+'_masked.pkl'))
    with np.load(OUT/'issued'/(site+'_held.npz')) as x:
        source = frame.set_index('center').loc[x['support']]
        query = frame.set_index('center').loc[x['ids']]
        np.testing.assert_array_equal(rows.center,x['ids'])
        assert query.newplate.all() and not source.newplate.any()
        coverage = matched(source,query)
        shift = abs(x['features'][-1,:,7]-x['features'][1,:,7])
    with np.load(original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
        np.testing.assert_array_equal(z['ids'],rows.center)
        y = z['values']
    def error(name):
        ix = [labels.index(k) for k in name.split('+')]
        return abs(pred[:,ix].mean(1)-y)
    difference = np.column_stack([error(groups[k]['winner'])-error('transfer940') for k in CHECKS])
    w = 1./rows.groupby('pair').pair.transform('size').to_numpy()/rows.pair.nunique()
    point = decompose(w[None],difference,coverage)[0]
    samples = np.vstack([decompose(draw,difference,coverage) for draw in sampling(rows,'date',32768)])
    ix = [packet['groups'].tolist().index(k)-packet['winners'].shape[1] for k in CHECKS]
    gap = max(near(samples.sum(1),packet['fixed_draws'][:,ix]),
              near(point.sum(0),[groups[k]['gain'] for k in CHECKS]))
    out = []
    for i in range(3):
        mask = coverage==i
        parts = {k:dict(gain=float(point[i,j]),bounds=np.quantile(samples[:,i,j],[.0125,.9875]).tolist())
                 for j,k in enumerate(CHECKS)}
        out.append(dict(matched=i,wells=int(mask.sum()),mass=float(w[mask].sum()),groups=parts,
                        median_absolute_smoothing=float(np.median(shift[mask])) if mask.any() else None))
    return dict(contributions=out,draws=len(samples),max_gap=gap)


def run(pin):
    report = json.loads(checked(OUT/'scores/summary.json',pin).read_text())
    assert __debug__ and report['study']==940
    banks = scorer.load(report['issued'])
    panels,sites = {},{}
    for file,h in report['files'].items():
        key = file[:-4]
        groups = report['panels'][key]['groups']
        with np.load(checked(OUT/'scores'/file,h)) as z:
            p = dict(z)
        panels[key] = dict(neural=contrast(p,'visible940','hidden940'),
                           tree=contrast(p,'tree940','tree_static940'),leaders=selected(p,groups))
        if key.endswith('_date'):
            site = key[:2]
            sites[site] = breakdown(site,banks[site],groups,p)
            print(site,sites[site]['max_gap'],flush=True)
    with (OUT/'support.json').open('x') as out:
        json.dump(dict(study=940,post_hoc=True,scores=pin,panels=panels,sites=sites),out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    run(sys.argv[1])
