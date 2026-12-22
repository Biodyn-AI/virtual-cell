"""877 replay. No imports from the issuer or evaluator. Recompute every field and draw."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell')
OUT = ROOT / 'analyses/2026-12-19-systems-growth-recovery'
OLD = ROOT / 'backups/2026-12-06-repeat-study/published_release_copies'
PINS = {
    'nci_unmeasured_issued': 'd822bf046dd23f38dab36555aa65953a2c0623eb7924599caad127145584b72b',
    'nci_vote_historical': '5c09762dd30b018c46c477f1d0795d9e1badc4220dd5470444842eb2c2710473',
    'nci_unmeasured_scored': 'ea9230549e0593314333e724f2f20f06fb92e4e61ea37da023a7cc6ed5585745',
}


def checked(file,sha):
    if file.is_symlink() or hashlib.sha256(file.read_bytes()).hexdigest()!=sha:
        raise ValueError('Digest mismatch for '+str(file))
    return file


def original(stem,key):
    pin = PINS[stem]
    base = OLD/(stem+'_'+pin[:12])/'data'
    history = stem=='nci_vote_historical'
    if history:
        key = '2026-12-17-nci-466/'+key
    index = checked(base/('historical.sha256' if history else 'release.sha256'),pin)
    rows = [line[:64] for line in index.read_text().splitlines() if line[66:]==key]
    assert len(rows)==1
    return checked(base/key,rows[0])


def field(labels):
    entries = [(i,) for i in range(len(labels)-1)]
    entries.extend((i,j) for i in range(len(labels)-1) for j in range(i+1,len(labels)-1))
    entries.append((len(labels)-1,))
    names = ['+'.join(labels[i] for i in pair) for pair in entries]
    if len(set(names))!=len(names):
        raise ValueError('Repeated method')
    return names,entries


def pair_average(losses,pair):
    return pd.DataFrame(losses).groupby(np.asarray(pair)).mean().mean(axis=0).to_numpy()


def deletions(frame,third):
    labels = ['all']
    masks = [np.ones(len(frame),bool)]
    for key in ('pair','line',third):
        for v in sorted(set(frame[key])):
            labels.append(key+'='+str(v))
            masks.append((frame[key]!=v).to_numpy())
    design = np.zeros((len(masks),len(frame)))
    pair = frame.pair.to_numpy()
    for i,mask in enumerate(masks):
        group = pd.Series(pair[mask])
        local = 1/group.groupby(group).transform('size').to_numpy()
        design[i,mask] = local/local.sum()
    return labels,design


def sampling(frame,third,n):
    rng = np.random.default_rng(20261207)
    columns = [pd.factorize(frame[k],sort=True) for k in ('pair','line',third)]
    unit = (1/frame.groupby('pair').pair.transform('size').to_numpy()).astype('float32')
    for j in range(0,n,40):
        weights = np.tile(unit,(min(40,n-j),1))
        for code,values in columns:
            size = len(values)
            multiplicity = rng.multinomial(size,[1/size]*size,len(weights))
            weights *= multiplicity.astype('float32')[:,code]
        denominator = weights.sum(axis=1,keepdims=True)
        nz = denominator[:,0]>0
        if nz.any():
            yield weights[nz].astype('float64')/denominator[nz]


def minima(losses,groups):
    return np.column_stack([losses[:,idx].min(axis=1) if len(idx) else np.full(len(losses),np.inf)
                            for idx in groups])


def near(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=2.e-9)
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))


def limits(record,delta):
    assert set(record)=={'0.95','0.975','0.99375'}
    for key,bounds in record.items():
        tail = 50*(1-float(key))
        near(bounds,np.percentile(delta,[tail,100-tail]))


def descriptive(delta,nd):
    omissions = delta[1:nd]
    return dict(gain=float(delta[0]),interval97_5=np.percentile(delta[nd:],[1.25,98.75]).tolist(),
                omissions_positive=int((omissions>2.e-9).sum()),omissions_tied=int((abs(omissions)<=2.e-9).sum()),
                worst_deletion=float(omissions.min()))



def common_points(a,b,ff,fg):
    return np.flatnonzero((np.asarray(a)<ff-2.e-9)&(np.asarray(b)<fg-2.e-9)).tolist()



def replay(key,rows,labels,p,y,report,pin,shared):
    t = time.monotonic()
    group = key.split('_')[1]
    third = 'experiment' if group=='experiment' else 'date'
    names,entries = field(labels)
    assert len(entries)==29891
    with np.load(checked(OUT/'scores'/(key+'.npz'),pin)) as archive:
        saved = dict(archive)
    assert names==saved['names'].tolist()
    groups = [np.arange(29890),np.arange(244)]
    groups.extend(np.asarray([i for i,method in enumerate(entries) if max(method)<k]) for k in (240,239))
    order = ['all','singles','historical','original466','466_winner','single_winner',
             'nci','anchor','communicating','disconnected','disconnected_blend']
    assert saved['groups'].tolist()==order==list(report['groups'])
    tags,deleted = deletions(rows,third)
    assert saved['omissions'].tolist()==tags
    nd = len(tags)
    w = np.empty((nd+2048,len(rows)))
    w[:nd] = deleted
    del deleted
    used = nd
    for b in sampling(rows,third,2048):
        w[used:used+len(b)] = b
        used += len(b)
    w = w[:used]
    assert report['draws']==used-nd
    # Compare gains directly before taking minima. This reverses the order of
    # subtraction and weighting used by the issuing team.
    nominee = abs(y-p[:,-1])
    residual = p-y[:,None]
    actual = np.full((used,4),np.inf)
    distinct = np.full(used,np.inf)
    identity = names.index("anchor+communicating")
    asserted = np.full_like(actual,np.nan)
    points = np.zeros(len(entries))
    left,right = np.array([(min(u),max(u)) for u in entries]).T
    for i in range(0,len(entries),300):
        part = slice(i,i+300)
        end = min(i+300,len(entries))
        loss = .5*np.abs(residual[:,left[part]]+residual[:,right[part]])
        points[part] = pair_average(loss,rows.pair)
        gain = w@(loss-nominee[:,None])
        cuts = [ids[(ids>=i)&(ids<end)]-i for ids in groups]
        actual = np.minimum(actual,minima(gain,cuts))
        separate = cuts[0][cuts[0]+i!=identity]
        if len(separate):
            distinct = np.minimum(distinct,gain[:,separate].min(axis=1))
        a,c = np.where((saved['winners']>=i)&(saved['winners']<end))
        asserted[a,c] = gain[a,saved['winners'][a,c]-i]
    for j,ids in enumerate(groups):
        assert np.isin(saved['winners'][:,j],ids).all()
    gap = near(actual,asserted)
    point_gap = near(points,saved['mae'])
    old = pd.read_csv(original('nci_vote_historical',key+'_points.csv')).set_index('name')
    assert len(old)==28681
    old_gap = near(pd.Series(points,index=names).loc[old.index],old.mae)
    fixed = [names.index(old.mae.drop('vote_eb').idxmin()),int(np.argmin(points[:244])),
             labels.index('nci'),240,241,242,243]
    direct = np.column_stack([np.abs(p[:,entries[i]].mean(1)-y)-nominee for i in fixed])
    joint = np.column_stack((actual,w@direct))
    gain_gap = near(joint,saved['gains'])
    options = [240,241,242,243,names.index("disconnected+disconnected_blend"),len(entries)-1]
    options.extend(i for i in shared if i not in options)
    reference = np.column_stack([np.abs(p[:,entries[i]].mean(1)-y)-nominee for i in options])
    vs_previous = actual[:,[2]]-w@reference
    supplement = dict(excluding_identity=descriptive(distinct,nd),
                      best_distinct=names[int(np.argmin(np.where(np.arange(len(entries))==identity,np.inf,points)[:-1]))],
                      candidate_vs_previous={names[i]:dict(mae=points[i],**descriptive(vs_previous[:,j],nd))
                                             for j,i in enumerate(options)})
    del w
    long = np.vstack([b@direct for b in sampling(rows,third,32768)])
    long_gap = near(long,saved['fixed_draws'])
    assert len(long)==report['fixed_draws']
    near(points[-1],report['mae'])
    assert report['rank']==1+int(np.sum(saved['mae'][:-1]<saved['mae'][-1]))
    assert 1+np.sum(points[:-1]<points[-1]-2.e-9)<=report['rank']<=1+np.sum(points[:-1]<=points[-1]+2.e-9)
    assert report['pairs']==rows.pair.nunique() and report['wells']==len(rows)
    for j,k in enumerate(order):
        info = report['groups'][k]
        rival = names.index(info['winner'])
        assert (rival in groups[j]) if j<4 else (rival==fixed[j-4])
        near(points[rival],info['mae'])
        near(points[rival]-points[-1],info['gain'])
        near(100*(points[rival]-points[-1])/points[rival],info['pct'])
        near(joint[0,j],info['gain'])
        near(joint[1:nd,j].min(),info['worst_deletion'])
        assert info["negative"]==int((saved["gains"][1:nd,j]<=0).sum())
        assert int((joint[1:nd,j]<-2.e-9).sum())<=info["negative"]<=int((joint[1:nd,j]<=2.e-9).sum())
        limits(info['ci'],joint[nd:,j])
        if j>=4:
            limits(info['fixed_ci'],long[:,j-4])
    print(key,'replayed',round(time.monotonic()-t,1),flush=True)
    return dict(post_hoc=supplement,point_gap=point_gap,prior_gap=old_gap,selection_gap=gap,contrast_gap=gain_gap,
                fixed_gap=long_gap,omissions=nd-1,draws=used-nd,fixed_draws=len(long))


def main(issue_pin,score_pin):
    if not __debug__:
        raise ValueError('Verification requires assertions')
    scores = json.loads(checked(OUT/'scores/summary.json',score_pin).read_text())
    issued = json.loads(checked(OUT/'issued/issued.json',issue_pin).read_text())
    assert scores['issued']==issue_pin and scores['study']==issued['study']==877
    assert issued['bank']==PINS['nci_vote_historical'] and scores['outcomes']==PINS['nci_unmeasured_scored']
    checked(Path('scripts/systems_growth_recovery.py'),issued['code'])
    checked(Path('docs/repeat_systems_growth_recovery_plan.md'),issued['plan'])
    checked(Path('scripts/systems_growth_recovery_score.py'),scores['code'])
    reports = {}
    verified = {s:checked(OUT/'issued'/(s+'.npz'),issued['files'][s+'.npz']) for s in ('FF','FG')}
    points = []
    limits_old = []
    for s in ("FF","FG"):
        key = s+"_date"
        path = checked(OUT/("scores/"+key+".npz"),scores["files"][key+".npz"])
        with np.load(path) as a:
            points.append(a["mae"])
            names = a["names"].tolist()
        limits_old.append(scores["panels"][key]["groups"]["historical"]["mae"])
    shared = common_points(*points,*limits_old)
    print("Both below historical point best",[names[i] for i in shared],flush=True)
    for site,n in [('FG',3960),('FF',11187)]:
        rows = pd.read_csv(original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        with np.load(original('nci_vote_historical',site+'_issued.npz')) as prior, \
                np.load(verified[site]) as new, \
                np.load(original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as answers:
            for z in (prior,new,answers):
                np.testing.assert_array_equal(rows.center,z['ids'])
            labels = list(prior['names'])+list(new['names'])
            p = np.column_stack([prior['values'],new['values']])
            y = answers['values']
        assert p.shape==(n,245) and y.shape==(n,) and labels[-1]=='recovery'
        near(p[:,240],p[:,[labels.index(k) for k in ('curve_tree','curve_tree','analog_tree','base_ensemble')]].mean(1))
        near(p[:,243],p[:,[240,242]].mean(1))
        near(p[:,244],p[:,[240,241]].mean(1))
        one = set(k for k,sub in rows.groupby('pair') if len(set(sub.line))==1)
        single = rows.pair.isin(one).to_numpy()
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            mask = {'single':single,'multiple':~single}.get(view,np.ones(n,bool))
            reports[key] = replay(key,rows[mask],labels,p[mask],y[mask],scores['panels'][key],
                                  scores["files"][key+".npz"],shared)
    decisions = {}
    for group in ('all','disconnected_blend'):
        panels = [scores['panels'][s+'_date']['groups'][group] for s in ('FF','FG')]
        decisions[group] = all(min(z['ci']['0.975'][0],z['worst_deletion'])>0 for z in panels)
    assert decisions==scores['passed']
    record = dict(shared=[names[i] for i in shared],study=877,issue=issue_pin,scores=score_pin,passed=decisions,panels=reports,
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (OUT/'verification.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main(*sys.argv[1:])
