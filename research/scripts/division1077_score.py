"""1077. Recording-balanced comparison against all 150,741 alternatives."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
from scripts import division1077 as m
from scripts.division1040_score import outcomes,contrast
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as score

PREV = m.last.HOME/'assessment'
OUT = m.HOME/'assessment'
SCORES = '3d2c302c3fbb64febe6e2df3953f229dbe72705370e4620cca09ee1389df27cd'
REVIEW = 'fa3933e6bd52aed8eab4040615dd50fa4e7da866abb8bbe25f9333b3562e2fbd'
NEW = m.NAMES[:-1]+[a+'+'+c for a,c in combinations(m.NAMES[:-1],2)]
MATCH = [0,1,10]
# Prior studies saved each nominee and the eight new singletons, then 28 pairs.
IND = np.array([i for i in range(259) if i%37<9])


def reduce(w,base,original,extra,prior,new,chance):
    first = w@original
    rest = w@extra
    earlier = np.minimum(np.minimum(base,rest.min(1)),w@prior)
    additions = w@new
    singles = np.column_stack((first,rest[:,IND],w@prior,additions[:,:10]))
    return dict(individual=singles,full=np.minimum(earlier,additions.min(1)),
                history1068=earlier,singles=singles.min(1),public=first[:,24:26].min(1),
                original=first[:,:26].min(1),controls=additions.min(1),
                refits=additions[:,MATCH].min(1),assignment=w@chance)


def decisions(panels):
    both = [panels[s]['all']['comparisons'] for s in ('Clemson20','Granada')]
    ok = all(min(c['full']['absolute']['99375'][0],c['full']['omission'][0],
                 c['assignment']['absolute']['975'][0])>0 for c in both)
    names = ['refits']+[k for k in m.NAMES[:-1] if k!='state1077_full']
    return ok,ok and all(c[k]['absolute']['975'][0]>0 for c in both for k in names)


def evaluate(site,view,packet,lag,previous):
    file = site+'_'+view+'.npz'
    ref = previous['panels'][site][view]
    bank = b.load(b.checked(PREV/file,previous['files'][file]))
    p = packet['pred']
    use = lag>=0 if view=='resolved' else np.ones(len(lag),bool)
    units = np.unique(packet['field'][use])
    np.testing.assert_array_equal(units,bank['units'])
    new,trial,chance = score.losses(packet['field'][use],packet['hour'][use],lag[use]>0,p[use,:-1],[p[use,-1]])
    original,extra,prior,base = (bank[k] for k in ('base_singles','extras','candidate','base_minima'))
    n = len(units)
    assert extra.shape==(n,259) and original.shape==(n,548) and new.shape==(n,55)
    assert abs(prior.mean()-ref['nominee'])<1.e-13
    single_names = bank['comparisons'][:611].tolist()+['pairs1068']+m.NAMES[:-1]
    np.testing.assert_array_equal(bank['labels'][IND],single_names[548:611])
    assert len(set(single_names))==622
    draws,mass = score.draws(n)
    w = np.vstack((np.full((1,n),1./n),(1.-np.eye(n))/(n-1),draws))
    assert len(w)==len(base)
    sample = np.empty((len(w),630))
    for k in range(0,len(w),96):
        sl = slice(k,k+96)
        z = reduce(w[sl],base[sl],original,extra,prior,new,chance)
        sample[sl] = np.column_stack(list(z.values()))
    names = single_names+list(z)[1:]
    points = np.r_[bank['base_points'],extra.mean(0),prior.mean(),new.mean(0)]
    assert len(points)==150741
    earlier = ref['comparisons']['full']
    assert abs(earlier['brier']-np.min(points[:150685]))<1.e-13
    old_winner = earlier['winner'] if earlier['brier']<=prior.mean() else 'pairs1068'
    new_winner = NEW[new.mean(0).argmin()]
    leader = old_winner if sample[0,623]<=sample[0,627] else new_winner
    winners = single_names+[leader,old_winner,single_names[sample[0,:622].argmin()],
                single_names[24+sample[0,24:26].argmin()],single_names[sample[0,:26].argmin()],
                new_winner,NEW[MATCH[new.mean(0)[MATCH].argmin()]],'assignment']
    errors = w@trial
    omit = sample[1:n+1]-errors[1:n+1,None]
    checks = {}
    for j,(key,label) in enumerate(zip(names,winners,strict=True)):
        checks[key] = contrast(label,sample[0,j],errors[0],sample[n+1:,j],errors[n+1:],mass,omit[:,j])
    assert abs(checks['full']['brier']-points.min())<1.e-13
    # Screen every new individual and half-mixture against the identical historic field.
    # This is diagnostic only. The nominee is not selected here.
    screen = {}
    deltas = w@new
    for j,key in enumerate(NEW):
        screen[key] = contrast(old_winner,sample[0,623],deltas[0,j],sample[n+1:,623],
                               deltas[n+1:,j],mass,sample[1:n+1,623]-deltas[1:n+1,j])
    with (OUT/file).open('xb') as f:
        np.savez_compressed(f,recordings=units,controls=new,trial=trial,chance=chance,
                            comparisons=names,omissions=omit,screen=NEW,
                            screen_omissions=sample[1:n+1,623,None]-deltas[1:n+1])
    print(site,view,errors[0],leader,checks['full']['pct'],flush=True)
    return dict(n=int(use.sum()),events=int((lag[use]>0).sum()),interruptions=int((lag[use]<0).sum()),
                units=n,draws=int(mass.sum()),rivals=len(points),rank=int((points<errors[0]).sum())+1,
                nominee=errors[0],comparisons=checks,screen=screen)


def authenticate(pin,release,assessment):
    m.freeze('frozen',pin)
    m.freeze('assessment',assessment)
    issued = json.loads(b.checked(m.HOME/'issued.json',release).read_text())
    assert issued['lock']==pin and issued['study']==1077 and issued['names']==m.NAMES
    assert issued['auxiliary']==m.SOURCE and issued['prior']==m.ISSUED
    b.checked(m.HOME/'model.npz',issued['model'])
    prior = json.loads(b.checked(PREV/'scores.json',SCORES).read_text())
    review = json.loads(b.checked(m.last.HOME/'verification.json',REVIEW).read_text())
    assert prior['issued']==m.ISSUED and review['scores']==SCORES and review['decisions']
    for k,sha in [('scores',SCORES),('verification',REVIEW),('issued',m.ISSUED)]:
        b.checked(Path('results/division1068_'+k+'.json'),sha)
    for site in b.SITES:
        file = site+'.npz'
        packet = b.load(b.checked(m.HOME/file,issued['sites'][site]['file']))
        earlier = m.packet(site,m.last.HOME,m.ISSUED)
        for k in ('key','field','birth','hour'):
            np.testing.assert_array_equal(packet[k],earlier[k])
        np.testing.assert_array_equal(packet['names'],m.NAMES)
        assert np.isfinite(packet['pred']).all() and np.all((packet['pred']>=0.)&(packet['pred']<=1.))
    return issued,prior


def run(pin,release,assessment):
    issued,prior = authenticate(pin,release,assessment)
    OUT.mkdir()
    panels = {}
    for site in b.SITES:
        packet = b.load(b.checked(m.HOME/(site+'.npz'),issued['sites'][site]['file']))
        lag = outcomes(site,packet)
        panels[site] = {view:evaluate(site,view,packet,lag,prior) for view in ('all','resolved')}
    ok,joint = decisions(panels)
    record = dict(study=1077,issued=release,lock=pin,assessment=assessment,prior=SCORES,
                  files={f.name:b.digest(f) for f in OUT.glob('*.npz')},panels=panels,
                  passed=ok,joint=joint)
    print('Scores',m.old.save(OUT/'scores.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
