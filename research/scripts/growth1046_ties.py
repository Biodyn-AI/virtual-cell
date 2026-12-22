"""Supplementary 1046 replay. Recognize identity only in the secondary start contrast."""
import json
import sys
import numpy as np
import pandas as pd
from scripts.growth1046_verify import predictions,spec,src,v


def exact_gain(delta,winners,identity,start,old):
    # A previous winner may literally be the unaltered starting prediction.
    # Prove identity from its ID and original array, independently of its score.
    np.testing.assert_array_equal(start,old)
    same = winners==identity
    error = delta[same]
    largest = float(np.max(np.abs(error),initial=0.))
    assert largest<1.e-10
    details = dict(equal=int(same.sum()),positive_roundoff=int((error>0.).sum()),
                   largest_roundoff=largest)
    return np.where(same,0.,delta),details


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
    later,earlier = prior
    with np.load(v.checked(spec.previous.PREVIOUS/path,earlier['files'][path])) as first:
        labels = first['names'].tolist()
        historical_mae = first['mae']
    with np.load(v.checked(spec.previous.OUT/path,later['files'][path])) as prev:
        ids = [prev['groups'].tolist().index(k) for k in ('all','matched')]
        gains = prev['gains'][:,ids]
        absolute = gains+losses[:,[-1]]
        prior_best = np.minimum(absolute,losses[:,[-1]])
        old_winners = np.where(gains<=0,prev['winners'][:,ids],117737)
        old_labels = labels+prev['names'].tolist()+['crossed1039']
        points = np.r_[historical_mae,prev['mae'],losses[0,-1],losses[0,:45]]
        np.testing.assert_array_equal(prev['omissions'],tags)
    control = losses[:,:45].min(1)
    choices = np.column_stack([np.minimum(prior_best,control[:,None]),prior_best,control])
    minimum = choices-losses[:,[-2]]
    delta = np.vstack([block@fixed for block in blocks()])
    rest = np.vstack([block@fixed for block in v.sampling(r,tag,32768)])
    assert rec['rank']==1+(points<rec['mae']).sum() and rec['fixed_draws']==len(rest)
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
                prior_row = ix<117738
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
                    v.near(choices[~prior_row,j],losses[~prior_row,ix[~prior_row]-117738])
                winner = old_labels[ix[0]] if prior_row[0] else names[ix[0]-117738]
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
        identities = {}
        assert set(rec['screen'])==set(names)
        for j,k in enumerate(names):
            v.near(rec['screen'][k]['mae'],losses[0,j])
            for group,col in [('prior',0),('prior_matched',1)]:
                row = rec['screen'][k][group]
                g = prior_best[:,col]-losses[:,j]
                if k=='start1046':
                    same = 'timeless1039' if key.startswith('FF') else 'no_plate1039'
                    g,detail = exact_gain(g,winners[:,2+col],old_labels.index(same),p[:,0],
                                         p[:,10+spec.HISTORY.index(same)])
                    identities[group] = detail
                v.near(row['gain'],g[0])
                v.near(row['worst_deletion'],g[1:nd].min())
                assert row['negative']==(g[1:nd]<=0.).sum()
                v.limits(row['ci'],g[nd:])
        report = dict(gains=short_gap,fixed=fixed_gap,identities=identities)
    print(key,report,flush=True)
    return report


def main(pin,score_pin):
    assert pin=='60abdfadebb446bc0ea6d35f29d71be53b508278377bba8d59e9863884e5b4d6'
    assert score_pin=='f4cd6be9daeaf3028788d8ea38981ade1b9825415d560b431355be3b02e595d7'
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
            previous,_ = src.prior_packet(site,r.center)
            p = np.column_stack([z['values']]+[previous[k] for k in spec.HISTORY])
        n = r.pair.map(r.groupby('pair').line.nunique()).to_numpy()
        for view,mask in [('date',n>0),('experiment',n>0),('single',n==1),('multiple',n>1)]:
            key = site+'_'+view
            panels[key] = replay(key,r[mask],y[mask],p[mask],summary,prior)
    for view,items in summary['passed'].items():
        for k,passed in items.items():
            rows = [summary['panels'][s+'_'+view]['groups'][k] for s in ('FF','FG')]
            assert passed==all(r['negative']==0 and r['ci']['0.975'][0]>0 for r in rows)
    src.prev.write(spec.OUT/'verified.json',dict(study=1046,issued=pin,scores=score_pin,fits=check,
                     verifier="growth1046_ties.py",panels=panels))


if __name__=='__main__':
    main(*sys.argv[1:])
