"""Paired scoring against the complete 1052 field and every new alternative."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import growth1057 as src
from scripts import growth1052_score as field
from scripts import growth1039_score as previous

base,old = previous.base,previous.old
OUT = src.OUT/'scores'
SCORES = '8fd59c2346bdccfc13939fa4990d67688f9bfb4f0ecb809f48ae7b8add7c5644'
REVIEW = 'e22aec85338257edea2745727705588f04866176ee0d3a537d0483b3f4c030f7'
FIELDS = previous.FIELDS
HISTORY = ['robust1052','unshrunk1052','attention1046','mean1052+unshrunk1052']
FIXED = src.NAMES[:-1]+HISTORY


def locked(pin):
    receipt = src.OUT/'issued/issued.json'
    assert __debug__ and base.digest(receipt)==pin
    assert base.digest(Path('results/growth1057_issued.json'))==pin
    info = json.loads(receipt.read_text())
    assert info['plan']==base.digest(src.PLAN) and info['inputs']==src.PINS
    assert info['names']==src.NAMES and info['study']==1057
    for name,digest in info['files'].items():
        assert base.digest(receipt.parent/name)==digest
    manifest = src.OUT/'frozen.sha256'
    assert base.digest(manifest)==info['lock']
    for line in manifest.read_text().splitlines():
        sha,path = line.split('  ')
        assert base.digest(Path(path).relative_to('repo'))==base.digest(src.OUT/path)==sha
    review = Path('results/growth1052_verification.json')
    assert base.digest(review)==REVIEW and json.loads(review.read_text())['scores']==SCORES
    record = field.OUT/'summary.json'
    assert base.digest(record)==SCORES
    prior = json.loads(record.read_text())
    assert prior['issued']==src.PRIOR and prior['outcomes']==old.SCORED
    assert base.digest(Path('results/growth1052_issued.json'))==src.PRIOR
    return prior


def earlier(key,ref,controls,tags,prior):
    # Recover all 1052 minima on exactly the original schedule. Retain the
    # winner IDs in the previous numbering, then append 1052 and the controls.
    path = field.OUT/(key+'.npz')
    assert base.digest(path)==prior['files'][path.name]
    with np.load(path) as a:
        assert tags==a['omissions'].tolist() and a['groups'][:2].tolist()==FIELDS[:2]
        np.testing.assert_allclose(ref,a['sampled'][:,-1],atol=2.e-10,rtol=0.)
        best,winners = previous.select(a['gains'][:,:2],a['winners'][:,:2],ref,
                                      controls,117830)
    return best,winners


def describe(g,nd):
    return dict(gain=g[0],ci=old.stats(g[nd:]),worst_deletion=g[1:nd].min(),
                negative=int((g[1:nd]<=0.).sum()))


def evaluate(key,r,y,p,records):
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = old.omissions(r,third)
    nd = len(tags)
    ids = previous.control_pairs(len(src.NAMES))
    a,b = ids.T
    controls = .5*(p[:,a]+p[:,b])
    names = [src.NAMES[i] if i==j else src.NAMES[i]+'+'+src.NAMES[j] for i,j in ids]
    loss = np.abs(np.column_stack([controls,p[:,10:],p[:,9]])-y[:,None])
    sampled = np.vstack([w@loss,*(block@loss for block in old.draws(r,third,2048))])
    best,winners = earlier(key,sampled[:,45],sampled[:,:45],tags,records)
    short = np.column_stack([best,sampled[:,:9],sampled[:,45:-1]])-sampled[:,[-1]]
    contrast = np.column_stack([loss[:,:9],loss[:,45:-1]])-loss[:,[-1]]
    long = np.vstack([block@contrast for block in old.draws(r,third,32768)])
    keys = FIELDS+FIXED
    report = dict(wells=len(r),pairs=r.pair.nunique(),mae=sampled[0,-1],
                  first=bool(sampled[0,-1]<best[0,0]),
                  new_rank=int(1+(sampled[0,:45]<sampled[0,-1]).sum()),
                  omissions=nd-1,draws=len(short)-nd,fixed_draws=len(long),groups={},screen={})
    top = []
    for j,i in enumerate(winners[0]):
        if i>=117830:
            top.append(names[i-117830])
        elif i==117829:
            top.append('robust1052')
        else:
            top.append(records['panels'][key]['groups'][FIELDS[j%2]]['winner'])
    for j,(name,winner) in enumerate(zip(keys,top+FIXED,strict=True)):
        g = short[:,j]
        mae = sampled[0,-1]+g[0]
        row = dict(winner=winner,mae=mae,pct=100.*g[0]/mae,**describe(g,nd))
        if name in FIXED:
            row['fixed_ci'] = old.stats(long[:,j-len(FIELDS)])
        report['groups'][name] = row
    # Retain every control and internal pair against the reselected earlier field.
    for j,name in enumerate(names):
        report['screen'][name] = dict(mae=sampled[0,j],
            prior=describe(best[:,2]-sampled[:,j],nd),
            prior_matched=describe(best[:,3]-sampled[:,j],nd))
    path = OUT/(key+'.npz')
    np.savez_compressed(path,groups=keys,omissions=tags,gains=short,winners=winners,
                        names=names,mae=sampled[0,:45],fixed_draws=long,sampled=sampled)
    print(key,report['mae'],report['first'],report['groups']['all'],flush=True)
    return report


def main(pin):
    prior = locked(pin)
    OUT.mkdir()
    reader = base.release('nci_unmeasured_scored',old.SCORED,manifest='release.sha256')
    panels = {}
    for site in base.SIZES:
        r = base.roster(site,'held')
        with np.load(src.OUT/'issued'/(site+'.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            assert z['names'].tolist()==src.NAMES
            p = np.column_stack([z['values'],z['history']])
        with np.load(reader('held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            y = z['values']
        assert np.isfinite(y).all() and y.shape==(len(r),)
        complete = np.ones(len(r),bool)
        single = r.groupby('pair').line.transform('nunique').to_numpy()==1
        for view,mask in zip(('date','experiment','single','multiple'),
                             (complete,complete,single,~single),strict=True):
            key = site+'_'+view
            panels[key] = evaluate(key,r[mask],y[mask],p[mask],prior)
    files = {f.name:base.digest(f) for f in sorted(OUT.glob('*.npz'))}
    passed = {}
    for view in ('date','single','multiple'):
        passed[view] = {k:all(row['negative']==0 and row['ci']['0.975'][0]>0
                for row in (panels[s+'_'+view]['groups'][k] for s in base.SIZES))
                for k in FIELDS+FIXED}
    summary = dict(study=1057,issued=pin,prior=SCORES,outcomes=old.SCORED,
                   files=files,panels=panels,passed=passed,incremental=src.incremental(panels))
    src.write(OUT/'summary.json',summary)


if __name__=='__main__':
    main(*sys.argv[1:])
