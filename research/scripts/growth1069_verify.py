"""Verify 1069 signs and feasible numerical witnesses without running its solver."""
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts import systems_growth_recovery_verify as v

ROOT = v.ROOT/'analyses'
OUT = ROOT/'2026-12-21-growth-1069'
PINS = {
    '1039':'3862014025898c352dcc2f0e4514533e33dba3a1a52a5b5dbbe8d726ab9b9b65',
    '1057':'e50fe23efca806a95abfadf70457c139c13e648052da9b18756bf0c268a72737',
    '1063':'e611be74dc9e19c14a7cc061f1494deddae86700f5e8aecde10a5125fe1e2518',
}
SCORES = '71af63485586b5aacf6ae00fcdb6ff19c7a2eab67e65a2871795c306c160fc75'


def certify(x,w,signs,mix):
    assert (w>=0.).all() and (signs>=-127).all() and (signs<=127).all()
    assert (mix>=0).all() and mix.shape==(len(w),17) and w.shape==signs.shape
    for part in np.split(mix,[3,6],axis=1):
        np.testing.assert_allclose(part.sum(1),1.,atol=1.e-12,rtol=0.)
    # Enumerate signed scores of every Cartesian corner, with no pruning.
    signed = (w*signs)@x/127.
    corners = [signed[:,a]+signed[:,b]+signed[:,c]
               for a,b,c in product(range(3),range(3,6),range(6,17))]
    floor = np.min(corners,axis=0)
    upper = np.sum(w*abs((x@mix.T).T),axis=1)
    assert (floor<=upper+1.e-9).all()
    return floor,upper


def from_inputs(site,r,y):
    packets = {}
    file = site+'.npz'
    for k,pin in PINS.items():
        rec = json.loads(v.checked(Path('results/growth'+k+'_issued.json'),pin).read_text())
        folder = ROOT/('2026-12-21-growth-'+k)
        if k!='1063':
            folder = folder/'issued'
        with np.load(v.checked(folder/file,rec['files'][file])) as f:
            np.testing.assert_array_equal(f['ids'],r.center)
            packets[k] = dict(zip(f['names'],f['values'].T,strict=True))
            if k=='1063':
                plain_full,adjusted,previous = f['history'].T
                neg,zero,one,large,d0,d1 = f['signal'].T
    a,b,c = packets.values()
    full = adjusted-previous
    base = np.column_stack([b[k+'1057']-full for k in ('low','linear','uncorrected')])
    v.near(plain_full,base.mean(1)+full)
    no_shift = np.zeros(len(y))
    corrections = [a[k+'1039']-a['anchor1039'] for k in ('timeless','no_plate')]
    neural = [no_shift,full,zero-one+full,one-zero,.5*(one-neg),full+.5*d0,full+d1,
              1.5*full,large-one+full,full-.5*d1,full+.5*d1]
    v.near(base.mean(1)+neural[-1],c['common1063'])
    v.near(previous+neural[-1],c['tangent1063'])
    return np.column_stack([base-y[:,None],no_shift,*corrections,*neural]),abs(previous+neural[-1]-y)


def review(k,r,x,ref,summary,prior):
    label = k+'.npz'
    tag = 'experiment' if k.endswith('experiment') else 'date'
    tags,w = v.deletions(r,tag)
    nd = len(tags)
    row = summary['panels'][k]
    with np.load(v.checked(OUT/label,summary['files'][label])) as saved:
        assert saved['tags'].tolist()==tags
        s,m = saved['signs'],saved['diagnostic_mix']
        lower,upper,best = saved['lower'],saved['upper'],saved['best']
    def blocks():
        for j in range(0,len(w),40):
            yield w[j:j+40]
        yield from v.sampling(r,tag,2048)
    start = 0
    check = []
    for block in blocks():
        sl = slice(start,start+len(block))
        check.append(np.column_stack([*certify(x,block,s[sl],m[sl]),block@ref]))
        start += len(block)
    floor,ceil,sampled = np.vstack(check).T
    assert start==len(lower)==len(m)==len(s)
    gap = max(v.near(floor,lower),v.near(ceil,upper))
    with np.load(v.checked(ROOT/'2026-12-21-growth-1063/scores'/label,prior['files'][label])) as f:
        assert f['omissions'].tolist()==tags and f['groups'][:2].tolist()==['all','matched']
        v.near(sampled,f['sampled'][:,-1])
        v.near(best,np.minimum(sampled[:,None],sampled[:,None]+f['gains'][:,:2]))
    assert (row['wells'],row['pairs'],row['draws'],row['omissions'])==(len(r),r.pair.nunique(),len(s)-nd,nd-1)
    v.near([floor[0]-1.e-8,ceil[0]+1.e-8],[row['floor'],row['feasible']])
    v.near(np.percentile(ceil-floor,[50,95,100]),row['gap_percentiles'])
    for j,key in enumerate(('all','matched')):
        z = row[key]
        g = best[:,j]-floor+1.e-8
        v.near([g[0],g[1:nd].min(),best[0,j]],[z['point'],z['worst_omission'],z['rival']])
        assert z['nonpositive_draws']==(g[nd:]<=0).sum()
        assert z['impossible_omissions']==(g[1:nd]<=0).sum()
        v.limits(z['endpoints'],g[nd:])
        assert z['excluded']==(g[1:nd].min()<=0 or np.percentile(g[nd:],1.25)<=0)
    print(k,len(lower),gap,flush=True)
    return dict(certificates=len(lower),max_gap=gap)


def verify(pin):
    assert __debug__
    record = json.loads(v.checked(OUT/'summary.json',pin).read_text())
    prior = json.loads(v.checked(Path('results/growth1063_scores.json'),SCORES).read_text())
    assert record['outcomes']==prior['outcomes'] and prior['issued']==PINS['1063']
    v.checked(Path('docs/growth1069_plan.md'),record['plan'])
    v.checked(Path('scripts/growth1069.py'),record['source'])
    panels = {}
    for site in ('FF','FG'):
        r = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            x,ref = from_inputs(site,r,z['values'])
        single = r.groupby('pair').line.transform('nunique').to_numpy()==1
        for view,mask in [('date',single|~single),('experiment',single|~single),('single',single),('multiple',~single)]:
            k = site+'_'+view
            panels[k] = review(k,r[mask],x[mask],ref[mask],record,prior)
    for kind in ('all','matched'):
        assert record['excluded'][kind]==any(record['panels'][s+'_date'][kind]['excluded'] for s in ('FF','FG'))
    with (OUT/'verification.json').open('x') as out:
        json.dump(dict(study=1069,summary=pin,prior=SCORES,panels=panels),out,indent=2)
        out.write('\n')


if __name__=='__main__':
    verify(sys.argv[1])
