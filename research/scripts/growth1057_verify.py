"""Independent pointwise reconstruction and paired replay for study 1057."""
import json
import sys
import numpy as np
import pandas as pd
from scripts import growth1057 as src
from scripts import growth1057_score as spec
from scripts import systems_growth_recovery_verify as v


def independent(components,singles,raw,reference):
    low,linear,uncorrected = components.T
    shared = (low+linear+uncorrected)/3.
    d = raw[:,-1]-raw[:,0]
    clipped = np.minimum(singles,100.)
    action = clipped.prod(1)*.01
    negative = singles.min(1)<0.
    action[negative] = singles[negative].min(1)
    return np.vstack([shared,low+d,linear+d,uncorrected+d,reference+d,
                      action,action+d,shared+7.*d/20.,shared-raw[:,0]+raw[:,2],shared+d]).T


def predictions():
    checks = {}
    with src.archive.archived('consensus_linked','training.npz') as z:
        levels = z['pred'][46870:].mean(1)
    for site,reference in zip(('FF','FG'),np.split(levels,[11187])):
        h = src.prev.packet(site,'held')
        old = h['values']
        with src.archive.archived('coverage',site+'.npz') as c:
            assert c['names'][[0,3,6]].tolist()==['low979','linear979','uncorrected979']
            np.testing.assert_array_equal(c['ids'],h['ids'])
            components = c['values'][:,[0,3,6]]
        # Check the earlier registration directly. No use of the new forecast code.
        folder = src.prev.OUT/'issued'
        info = json.loads(v.checked(folder/'issued.json',src.PRIOR).read_text())
        name = site+'.npz'
        with np.load(v.checked(folder/name,info['files'][name])) as p:
            np.testing.assert_array_equal(h['ids'],p['ids'])
            assert p['names'][[9,7,0]].tolist()==['robust1052','unshrunk1052','mean1052']
            robust,full,mean = p['values'][:,[9,7,0]].T
        earlier = np.column_stack([robust,full,old[:,9],(full+mean)/2.])
        prior_update = (old[:,9]-old[:,0])/.35
        v.near(prior_update,h['raw'][:,7]-h['raw'][:,0])
        v.near(prior_update,full-old[:,0])
        singles = 100.-25.*np.sinh(h['query'][:,:6].reshape(-1,2,3)[:,:,1])
        values = independent(components,singles,h['raw'],reference)
        with np.load(src.OUT/'issued'/name) as z:
            np.testing.assert_array_equal(z['ids'],h['ids'])
            checks[site] = dict(predictions=v.near(z['values'],values),
                        history=v.near(z['history'],earlier),update=v.near(z['values'][:,-1]-
                                                       z['values'][:,0],prior_update))
        print(site,checks[site])
    return checks


def replay(key,r,y,p,summary,prior):
    rec = summary['panels'][key]
    tag = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = v.deletions(r,tag)
    nd = len(tags)
    ctrl = [p[:,i] for i in range(9)]
    names = src.NAMES[:9]
    for i in range(9):
        for j in range(i+1,9):
            ctrl.append((p[:,i]+p[:,j])/2.)
            names.append(names[i]+'+'+names[j])
    e = np.abs(np.column_stack(ctrl)-y[:,None])
    nominee = abs(y-p[:,9])
    fixed = np.abs(p[:,[0,1,2,3,4,5,6,7,8,10,11,12,13]]-y[:,None])-nominee[:,None]
    def blocks():
        yield w
        yield from v.sampling(r,tag,2048)
    losses = np.vstack([block@np.column_stack([e,nominee,abs(y-p[:,10])]) for block in blocks()])
    assert rec['wells']==len(r) and rec['pairs']==len(set(r.pair))
    assert rec['omissions']==len(tags)-1 and rec['draws']==len(losses)-nd
    v.near(rec['mae'],v.pair_average(nominee,r.pair)[0])
    path = key+'.npz'
    with np.load(v.checked(spec.field.OUT/path,prior['files'][path])) as prev:
        np.testing.assert_array_equal(prev['omissions'],tags)
        v.near(prev['sampled'][:,-1],losses[:,-1])
        ids = [prev['groups'].tolist().index(k) for k in ('all','matched')]
        gains = prev['gains'][:,ids]
        absolute = gains+losses[:,[-1]]
        prior_best = np.minimum(absolute,losses[:,[-1]])
        old_winners = np.where(gains<=0,prev['winners'][:,ids],117829)
    control = losses[:,:45].min(1)
    choices = np.column_stack([np.minimum(prior_best,control[:,None]),prior_best,control])
    minimum = choices-losses[:,[-2]]
    delta = np.vstack([block@fixed for block in blocks()])
    rest = np.vstack([block@fixed for block in v.sampling(r,tag,32768)])
    assert rec['first']==(minimum[0,0]>0.)
    assert rec['new_rank']==1+(losses[0,:45]<rec['mae']).sum() and rec['fixed_draws']==len(rest)
    with np.load(v.checked(spec.OUT/path,summary['files'][path])) as bank:
        np.testing.assert_array_equal(bank['omissions'],tags)
        np.testing.assert_array_equal(bank['names'],names)
        np.testing.assert_array_equal(bank['groups'],spec.FIELDS+spec.FIXED)
        v.near(bank['mae'],losses[0,:45])
        check = np.column_stack([minimum,delta])
        short_gap = v.near(bank['gains'],check)
        fixed_gap = v.near(bank['fixed_draws'],rest)
        winners = bank['winners']
        for j,k in enumerate(spec.FIELDS+spec.FIXED):
            row = rec['groups'][k]
            gain = check[:,j]
            if j<5:
                ix = winners[:,j]
                prior_row = ix<117830
                if j==4:
                    assert not prior_row.any()
                if j in (2,3):
                    assert prior_row.all()
                if j<4:
                    col = j%2
                    np.testing.assert_array_equal(ix[prior_row],old_winners[prior_row,col])
                    if prior_row.any():
                        v.near(choices[prior_row,j],prior_best[prior_row,col])
                if (~prior_row).any():
                    v.near(choices[~prior_row,j],losses[~prior_row,ix[~prior_row]-117830])
                if prior_row[0]:
                    old_name = prior['panels'][key]['groups'][('all','matched')[j%2]]['winner']
                    winner = 'robust1052' if ix[0]==117829 else old_name
                else:
                    winner = names[ix[0]-117830]
                assert row['winner']==winner
            else:
                assert row['winner']==k
                v.limits(row['fixed_ci'],rest[:,j-5])
            v.near(row['mae'],gain[0]+rec['mae'])
            v.near(row['gain'],gain[0])
            v.near(row['pct'],gain[0]*100./row['mae'])
            v.near(row['worst_deletion'],gain[1:nd].min())
            assert row['negative']==(gain[1:nd]<=0.).sum()
            v.limits(row['ci'],gain[nd:])
        sampled = bank['sampled']
        v.near(sampled[:,:45],losses[:,:45])
        v.near(sampled[:,45],losses[:,-1])
        v.near(sampled[:,-1],losses[:,-2])
        v.near(sampled[:,46:-1]-sampled[:,[-1]],delta[:,10:])
        assert set(rec['screen'])==set(names)
        for j,k in enumerate(names):
            v.near(rec['screen'][k]['mae'],losses[0,j])
            for group,col in [('prior',0),('prior_matched',1)]:
                row = rec['screen'][k][group]
                g = prior_best[:,col]-losses[:,j]
                v.near(row['gain'],g[0])
                v.near(row['worst_deletion'],g[1:nd].min())
                assert row['negative']==(g[1:nd]<=0.).sum()
                v.limits(row['ci'],g[nd:])
        report = dict(gains=short_gap,fixed=fixed_gap)
    print(key,report,flush=True)
    return report


def main(pin,score_pin):
    prior = spec.locked(pin)
    summary = json.loads(v.checked(spec.OUT/'summary.json',score_pin).read_text())
    assert summary['issued']==pin and summary['prior']==spec.SCORES
    check = predictions()
    panels = {}
    for site in ('FF','FG'):
        r = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            y = z['values']
        with np.load(src.OUT/'issued'/(site+'.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            p = np.column_stack([z['values'],z['history']])
        n = r.pair.map(r.groupby('pair').line.nunique()).to_numpy()
        for view,mask in [('date',n>0),('experiment',n>0),('single',n==1),('multiple',n>1)]:
            key = site+'_'+view
            panels[key] = replay(key,r[mask],y[mask],p[mask],summary,prior)
    for view,items in summary['passed'].items():
        for k,passed in items.items():
            rows = [summary['panels'][s+'_'+view]['groups'][k] for s in ('FF','FG')]
            assert passed==all(r['negative']==0 and r['ci']['0.975'][0]>0 for r in rows)
    for view,success in summary['incremental'].items():
        rows = [summary['panels'][s+'_'+view]['groups']['plain1057'] for s in ('FF','FG')]
        assert success==all(r['worst_deletion']>0 and r['fixed_ci']['0.975'][0]>0 for r in rows)
    src.write(spec.OUT/'verified.json',dict(study=1057,issued=pin,scores=score_pin,fits=check,panels=panels))


if __name__=='__main__':
    main(*sys.argv[1:])
