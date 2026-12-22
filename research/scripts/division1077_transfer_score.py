"""Exploratory 1077 marker assessment and alternate arithmetic checks."""
from itertools import combinations
import json
import sys
import numpy as np
from scripts import division1077_transfer as t
from scripts.division1077_transfer import m,b,previous as v
from scripts import division1077_score as s

LOCK = '5d7e84662741bcf6786e802520f8249c2d363f86c98a56957e9f3b0692e5de57'
RELEASE = 'c2730aa61e207924c6d7eda71d7f484ea0eba9368d2ab246eec01540f884129c'
NAMES = t.NAMES[:-1]+['+'.join(pair) for pair in combinations(t.NAMES[:-1],2)]
OUT = t.OUT/'assessment'


def select(w,floor,old,prior,current):
    hist = np.minimum.reduce([floor,(w@old).min(1),(w@prior).min(1)])
    return hist,np.minimum(hist,(w@current).min(1))


def claim(panels):
    rows = [panels[site]['all']['groups'] for site in ('Clemson20','Granada')]
    return all(r['full']['omission'][0]>0 and r['full']['absolute']['99375'][0]>0
               and r['assignment']['absolute']['975'][0]>0 for r in rows)


def assess(site,view,issued,packet,prev,main,lag):
    file = site+'_'+view+'.npz'
    older = b.load(b.checked(s.PREV/file,prev['files'][file]))
    archive = b.load(b.checked(s.OUT/file,main['files'][file]))
    x,f,h = packet['pred'],packet['field'],packet['hour']
    units,own,chance,loss,use,_,_ = v.check.records(f,h,lag,x[:,:8],x[:,8],view)
    # Check Brier probabilities using both a Gram matrix and pair distances.
    checks = s.score.losses(f[use],h[use],lag[use]>0,x[use,:8],[x[use,8]])
    for calc,ref in zip(checks,[loss,own,chance],strict=True):
        np.testing.assert_allclose(calc,ref,rtol=0.,atol=1.e-12)
    np.testing.assert_equal(archive['recordings'],units)
    np.testing.assert_equal(older['units'],units)
    n = len(units)
    draws,mass = v.schedule(n)
    w = np.vstack([np.ones(n)/n,(1.-np.eye(n))/(n-1),draws])
    first = np.column_stack((older['extras'],older['candidate']))
    second = np.column_stack((archive['controls'],archive['trial']))
    prior,expanded = select(w,older['base_minima'],first,second,loss)
    previous = main['panels'][site][view]
    leader = previous['comparisons']['full']
    best = leader['winner'] if leader['brier']<=previous['nominee'] else 'state1077'
    assert abs(prior[0]-min(leader['brier'],previous['nominee']))<1.e-13
    recent = w@loss
    labels = ['full','history1077','controls','public','assignment','state1077',*NAMES]
    control = NAMES[recent[0].argmin()]
    pub = w@older['base_singles'][:,24:26]
    winners = [best if prior[0]<=recent[0].min() else control,best,control,
               ('tabicl','tabdpt')[pub[0].argmin()],'assignment','state1077',*NAMES]
    targets = np.column_stack([expanded,prior,recent.min(1),pub.min(1),w@chance,w@archive['trial'],recent])
    reference = w@own
    # Compare every sampled old field and its omission gains against the saved analysis.
    prev_values = targets[:,5]
    replay = v.verify_row(leader,np.minimum.reduce([older['base_minima'],(w@first).min(1),
                                (w@archive['controls']).min(1)]),prev_values,n,mass)
    points = np.r_[older['base_points'],first.mean(0),second.mean(0),loss.mean(0)]
    assert len(points)==150778 and abs(points.min()-expanded[0])<1.e-13
    def paired(name,rival,candidate):
        nonlocal replay
        row = s.contrast(name,rival[0],candidate[0],rival[n+1:],candidate[n+1:],mass,
                         (rival-candidate)[1:n+1])
        replay = max(replay,v.verify_row(row,rival,candidate,n,mass))
        return row
    groups = {k:paired(name,q,reference) for k,name,q in zip(labels,winners,targets.T,strict=True)}
    screen = {k:paired(best,prior,z) for k,z in zip(NAMES,recent.T,strict=True)}
    assert replay<1.e-8
    with (OUT/file).open('xb') as f:
        np.savez_compressed(f,recordings=units,controls=loss,trial=own,chance=chance,
                            comparisons=labels,omissions=(targets-reference[:,None])[1:n+1],
                            screen=NAMES,screen_omissions=(prior[:,None]-recent)[1:n+1])
    print(site,view,reference[0],groups['full']['pct'],groups['marker1077_start']['pct'],replay,flush=True)
    return dict(n=len(use),events=int((lag[use]>0).sum()),nominee=reference[0],rivals=len(points),
                rank=1+int((points<reference[0]).sum()),groups=groups,screen=screen,max_replay_error=replay)


def run(lock):
    m.freeze('transfer',LOCK)
    m.freeze('transfer_score',lock)
    base,prev = s.authenticate(v.MODEL,v.RELEASE,v.LOCK)
    issued = json.loads(b.checked(t.OUT/'issued.json',RELEASE).read_bytes())
    main = json.loads(b.checked(s.OUT/'scores.json',v.SCORES).read_bytes())
    assert issued['prior']==v.RELEASE and issued['lock']==LOCK and issued['plan']==t.PLAN
    b.checked(t.OUT/'model.npz',issued['model'])
    assert json.loads(b.checked(m.HOME/'verification.json',t.VERIFY).read_bytes())['scores']==v.SCORES
    OUT.mkdir()
    panels = {}
    for site in b.SITES:
        packet = m.packet(site,t.OUT,RELEASE)
        original = m.packet(site,m.HOME,v.RELEASE)
        assert base['sites'][site]['queries']==len(packet['pred'])
        for key in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[key],original[key])
        np.testing.assert_equal(packet['names'],t.NAMES)
        p = packet['pred']
        np.testing.assert_equal(p[:,7],original['pred'][:,8])
        np.testing.assert_allclose(p[:,8]*2,p[:,6]+p[:,7],rtol=0.,atol=1.e-15)
        np.testing.assert_allclose(p[:,8]+p[:,5],p[:,7]*2,rtol=0.,atol=1.e-15)
        lag = s.outcomes(site,packet)
        panels[site] = {view:assess(site,view,issued,packet,prev,main,lag) for view in ('all','resolved')}
    summary = dict(study=1077,exploratory=True,issued=RELEASE,lock=lock,prior=v.SCORES,
                   files={p.name:b.digest(p) for p in OUT.glob('*.npz')},panels=panels,passed=claim(panels))
    print(m.old.save(OUT/'scores.json',summary),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
