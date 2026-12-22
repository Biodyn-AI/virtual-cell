"""Study 1039. Score against every authenticated earlier alternative and the controls."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from scripts import growth1039 as src
from scripts import systems_growth_recovery_score as old

base = src.base
OUT = src.OUT/'scores'
PREVIOUS = src.ROOT/'2026-12-19-systems-growth-conditional/scores'
SCORES = '79ce7809bcf055e8c5d5eee5dda7092425dc23f33972a02ff1e083aaba307c31'
REVIEW = '5da938bafa80e08be6096e555c7ffed84eb1f1285cc9c6eaee256f65487445c2'
FIELDS = ['all','matched','prior','prior_matched','controls']
FIXED = src.NAMES[:-1]+['conditional1033','geometry951+no_experts974','linear979+uncorrected979']


def control_pairs(size):
    ids = list(range(size-1))
    return np.array([(i,i) for i in ids]+list(itertools.combinations(ids,2)))


def select(previous,saved,reference,errors,count):
    # 1033 compared earlier entrants to its nominee. Include that nominee here.
    historical = reference[:,None]+np.minimum(previous,0.)
    old_ids = np.where(previous<=0,saved,count-1)
    best = errors.min(1,keepdims=True)
    ids = count+errors.argmin(1)[:,None]
    return (np.column_stack([np.minimum(historical,best),historical,best]),
            np.column_stack([np.where(historical<=best,old_ids,ids),old_ids,ids]))


def locked(pin):
    receipt = src.OUT/'issued/issued.json'
    assert __debug__ and base.digest(receipt)==pin
    assert base.digest(Path('results/growth1039_issued.json'))==pin
    info = json.loads(receipt.read_text())
    assert info['plan']==base.digest(src.PLAN) and info['inputs']==src.PINS
    assert info['names']==src.NAMES and info['study']==1039
    for name,digest in info['files'].items():
        assert base.digest(receipt.parent/name)==digest
    manifest = src.OUT/'frozen.sha256'
    assert base.digest(manifest)==info['lock']
    for line in manifest.read_text().splitlines():
        sha,path = line.split('  ')
        assert base.digest(Path(path).relative_to('repo'))==base.digest(src.OUT/path)==sha
    review = Path('results/systems_growth_conditional_verification.json')
    assert base.digest(review)==REVIEW and json.loads(review.read_text())['scores']==SCORES
    record = PREVIOUS/'summary.json'
    assert base.digest(record)==SCORES
    prior = json.loads(record.read_text())
    assert prior['issued']==src.PINS['conditional'] and prior['outcomes']==old.SCORED
    return prior


def oracle(weights,target,delta,context):
    """Best possible scalar multipliers. Diagnostic uses test answers."""
    def minimum(subset):
        fixed = subset&(delta==0.)
        loss = weights[:,fixed]@abs(target[fixed])
        ix = np.flatnonzero(subset&~fixed)
        if not len(ix):
            return loss
        ix = ix[np.argsort(target[ix]/delta[ix])]
        for i in range(0,len(weights),40):
            block = weights[i:i+40,ix]
            mass = (block*abs(delta[ix])).cumsum(1)
            median = ix[(mass>=.5*mass[:,[-1]]).argmax(1)]
            factor = target[median]/delta[median]
            loss[i:i+40] += (block*abs(target[ix]-factor[:,None]*delta[ix])).sum(1)
        return loss
    return np.column_stack([minimum(np.ones(len(target),bool)),
                            sum(minimum(context==k) for k in np.unique(context))])


def evaluate(key,r,y,p,high,count,prior):
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = old.omissions(r,third)
    nd = len(tags)
    ids = control_pairs(len(src.NAMES))
    a,b = ids.T
    controls = .5*(p[:,a]+p[:,b])
    fixed = np.column_stack([p[:,:9],p[:,10:]])
    nominee = p[:,9]
    # The all-controls field includes all internal equal averages in addition to individuals.
    names = [src.NAMES[i] if i==j else src.NAMES[i]+'+'+src.NAMES[j] for i,j in ids]
    loss = np.abs(np.column_stack([controls,p[:,10:],nominee])-y[:,None])
    sampled = np.vstack([w@loss,*(block@loss for block in old.draws(r,third,2048))])
    earlier = PREVIOUS/(key+'.npz')
    assert base.digest(earlier)==prior['files'][earlier.name]
    with np.load(earlier) as z:
        assert tags==z['omissions'].tolist()
        previous = z['groups'].tolist()
        cols = [previous.index(k) for k in ('all','matched')]
        ref = sampled[:,len(ids)]
        labels = z['names']
        assert len(labels)==117692 and labels[-1]=='conditional1033'
        points = z['mae']
        np.testing.assert_allclose(ref[0],points[-1],rtol=0.,atol=2.e-10)
        before = z['gains'][:,cols]
        best,winners = select(before,z['winners'][:,cols],ref,sampled[:,:len(ids)],len(labels))
        for i,k in enumerate(('all','matched')):
            np.testing.assert_allclose(before[0,i],prior['panels'][key]['groups'][k]['gain'])
        def label(i):
            return str(labels[i]) if i<len(labels) else names[i-len(labels)]
        top = [label(i) for i in winners[0]]
    fixed_loss = np.abs(fixed-y[:,None])
    contrast = fixed_loss-loss[:,[-1]]
    short = np.column_stack([best,sampled[:,:9],sampled[:,len(ids):-1]])-sampled[:,[-1]]
    long = np.vstack([block@contrast for block in old.draws(r,third,32768)])
    keys = FIELDS+FIXED
    report = dict(wells=len(r),pairs=r.pair.nunique(),mae=sampled[0,-1],
                  rank=int(1+(points<sampled[0,-1]).sum()+(sampled[0,:len(ids)]<sampled[0,-1]).sum()),
                  omissions=nd-1,draws=len(short)-nd,fixed_draws=len(long),groups={})
    for j,(name,winner) in enumerate(zip(keys,top+FIXED,strict=True)):
        g = short[:,j]
        mae = sampled[0,-1]+g[0]
        row = dict(winner=winner,mae=mae,gain=g[0],pct=100.*g[0]/mae,ci=old.stats(g[nd:]),
                   worst_deletion=g[1:nd].min(),negative=int((g[1:nd]<=0).sum()))
        if name in FIXED:
            row['fixed_ci'] = old.stats(long[:,j-len(FIELDS)])
        report['groups'][name] = row
    if key.endswith('_date'):
        single = r.groupby('pair').line.transform('nunique').to_numpy()==1
        context = 4*single+2*high+(count>=54)
        target,delta = y-p[:,0],nominee-p[:,0]
        minimum = np.vstack([oracle(block,target,delta,context)
                             for block in itertools.chain([w],old.draws(r,third,2048))])
        ceiling = best[:,[2]]-minimum
        report['oracle'] = {}
        for j,k in enumerate(('global','stratified')):
            g = ceiling[:,j]
            report['oracle'][k] = dict(gain=g[0],ci=old.stats(g[nd:]),
                worst_deletion=g[1:nd].min(),negative=int((g[1:nd]<=0.).sum()),
                draws_nonpositive=int((g[nd:]<=0.).sum()))
        report['parts'] = {}
        for tag,mask in [('high',high),('ordinary',~high)]:
            v = w[0]*mask
            report['parts'][tag] = dict(n=int(mask.sum()),weight=v.sum(),gain=v@contrast[:,0],
                        movement=v@abs(p[:,0]-nominee),mae=v@loss[:,-1])
    else:
        ceiling = np.empty((0,2))
    path = OUT/(key+'.npz')
    np.savez_compressed(path,groups=keys,omissions=tags,gains=short,winners=winners,
                        names=names,mae=sampled[0,:len(ids)],fixed_draws=long,oracle=ceiling)
    print(key,report['mae'],report['rank'],report['groups']['all'],flush=True)
    return report


def decide(panels):
    decisions = {}
    for view in ('date','single','multiple'):
        def passed(k):
            return all(min(row['ci']['0.975'][0],row['worst_deletion'])>0
                for row in (panels[s+'_'+view]['groups'][k] for s in base.SIZES))
        decisions[view] = {k:passed(k) for k in FIELDS+FIXED}
    return decisions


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
            p = np.column_stack([z['values'],z['old'],z['left'],z['right']])
            high = z['high']
            count = z['counts']
        with np.load(reader('held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            y = z['values']
        assert np.isfinite(y).all() and y.shape==(len(r),)
        complete = np.ones(len(r),bool)
        single = r.groupby('pair').line.transform('nunique').to_numpy()==1
        for view,mask in zip(('date','experiment','single','multiple'),
                             (complete,complete,single,~single),strict=True):
            key = site+'_'+view
            panels[key] = evaluate(key,r[mask],y[mask],p[mask],high[mask],count[mask],prior)
    files = {f.name:base.digest(f) for f in sorted(OUT.glob('*.npz'))}
    summary = dict(study=1039,issued=pin,prior=SCORES,outcomes=old.SCORED,files=files,
                   panels=panels,passed=decide(panels))
    src.write(OUT/'summary.json',summary)


if __name__=='__main__':
    main(*sys.argv[1:])
