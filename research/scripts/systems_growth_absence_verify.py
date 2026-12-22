"""1008. Independent ridge and switch reconstruction and exhaustive score replay."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scripts import systems_growth_signal_verify as pre

v,parent,earlier = pre.v,pre.parent,pre.earlier
OUT = pre.OUT.with_name('2026-12-19-systems-growth-absence')
ISSUED = 'd167e633fdaa4429eb768ec002342a6a288f28051e017a8212ecfff01e66d9a4'
PRIOR = '6718e0efbae76b5eebcbe687669d45baecefe5dc074bb68a09298602d8affc40'
GATE = 'c12bca68ff5e4a68ff3ed945d887928b3e2b17cffbffeb33eb6772feb8627a7d'
CHECK = '2ed404ed438c042a8099f4a0d2974af3230d2edf582e1f0a3f695463e9ebf9fd'
NAMES = ['count1008','rotated1008','basic1008','no_high1008','linear1008',
         'direct1008','hard1008','unguarded1008','proxy1008','absence1008']
KEYS = ['all','previous']+['1003_'+k for k in pre.KEYS]+['singles','controls','matched','new_matched']


def registry(labels):
    base,members,old = pre.registry(labels[:-10])
    first = sorted(members[j][0] for j in old[-4])
    members += [(k,) for k in range(759,768)]
    for j in range(758,768):
        members.extend((i,j) for i in first)
        first.append(j)
    members.append((768,))
    names = ['+'.join(labels[i] for i in row) for row in members]
    def include(pool):
        return np.array([j for j,m in enumerate(members) if pool.issuperset(m)])
    seen = set(first)
    singles = np.array([j for j,m in enumerate(members) if len(m)==1 and m[0] in seen])
    matched = {i for j in old[-2] for i in members[j]}|{758}
    recent = set(range(759,768))
    return names,members,[np.arange(len(names)-1),np.arange(len(base)),*old,
            singles,include(recent),include(matched|recent),include(recent)]


def features(x,n,rates,a,b,mode):
    low,high = np.sort(x[:,[1,4]],axis=1).T
    curve = np.max(abs(x[:,::3]+x[:,2::3]-2*x[:,1::3]),axis=1)
    ordinary = [np.ones(len(n)),high>110.,(high-100.)*.05,(low-60.)*.025,
                (n-54.)*.2,(a-65.)/35.,(b-a)*.2,abs(a-b)*.2,curve*.025]
    common = np.clip(np.vstack(ordinary),-2.,2.)
    if mode=='basic':
        return common.T
    count = rates[:,0,0]
    q = rates[:,2 if mode=='rotated' else 1]
    extra = np.clip(np.vstack([count,q[:,0],4.*(q[:,0]-count),
                               q[:,3]/12.,np.log(q[:,2].clip(min=1.))/6.]),-2.,2.)
    if mode=='count':
        extra = extra[:1]
    if mode=='no_high':
        terms = common[[0,3,4,5,6,7,8]]
        selected = [6,5]
    else:
        terms = common
        selected = [] if mode=='linear' else [1,6,5]
    return np.vstack([terms,extra,*[extra*common[i] for i in selected]]).T


def refit(x,y,w,a,b):
    # Solve an augmented least-squares system, avoiding the normal equations.
    y0 = (np.abs(y-a)-np.abs(y-b))/np.abs(a-b).clip(min=1.)
    root = np.sqrt(w)
    matrix = np.vstack([x*root[:,None],np.eye(x.shape[1])[1:]*np.sqrt(.02)])
    objective = np.r_[root*y0,np.zeros(x.shape[1]-1)]
    return np.linalg.lstsq(matrix,objective,rcond=None)[0]


def switch(default,a,b,valid,z,mode):
    out = (a if mode=='proxy' else default).copy()
    for i in np.flatnonzero(valid):
        if mode=='direct':
            out[i] = b[i]
        elif mode=='unguarded' or ((b[i]<out[i] and b[i]<a[i]) or (b[i]>out[i] and b[i]>a[i])):
            t = float(z[i]>0) if mode=='hard' else min(1.,max(0.,z[i]))
            out[i] = t*b[i]+(1.-t)*out[i]
    return out


def training(files,packets,older):
    # The independent support review reconstructed all 10 prior packet columns.
    gate = json.loads(v.checked(OUT/'eligibility/eligibility.json',GATE).read_text())
    review = json.loads(v.checked(OUT/'support_review.json',CHECK).read_text())
    assert gate['eligible'] and review['eligible'] and review['eligibility']==GATE
    assert gate['panels']==review['panels']
    v.checked(Path('scripts/systems_growth_absence_check.py'),review['reviewer'])
    v.checked(Path('scripts/systems_growth_absence_support.py'),gate['code'])
    rows,votes,n,singles,y = pre.pre.pre.records(packets[3],older)
    with np.load(packets[2]['training.npz']) as f:
        p = f['p']
        v.near(p[:,:4],votes)
        np.testing.assert_array_equal(rows.center,f['ids'])
    m = len(y)
    x,counts,stats = [],[],[]
    for name,pin in gate['files'].items():
        with np.load(v.checked(OUT/'eligibility'/name,pin)) as z,np.load(packets[1][name]) as source:
            np.testing.assert_array_equal(z['ids'],source['ids'])
            x.extend(source['singles'])
            counts.extend(z['n'])
            stats.append(z['weights'])
    np.testing.assert_array_equal(n,counts)
    np.testing.assert_array_equal(singles,np.sort(np.array(x)[:,[1,4]],axis=1))
    h = np.vstack(stats)
    eligible = (n>53)&(h[:,1,2]>=16)&(h[:,1,1]>=32)
    a = (p[:,4]+p[:,5]+p[:,6])/3.
    b = .5*p[:,2]+.5*p[:,8]
    keep = eligible[:m]
    train = rows.loc[keep]
    w = 1./train.groupby(['site','pair']).pair.transform(len).to_numpy()
    for site in ('FF','FG'):
        mask = train.site==site
        w[mask] *= .5/w[mask].sum()
    trained = {}
    verified = {}
    with np.load(files['training.npz']) as saved:
        np.testing.assert_array_equal(rows.center,saved['ids'])
        np.testing.assert_array_equal(saved['train'],np.where(keep)[0])
        v.near(w,saved['mass'])
        for key in ['count','rotated','basic','no_high','linear','full']:
            design = features(np.array(x),n,h,a,b,key)
            beta = refit(design[:m][keep],y[keep],w,a[:m][keep],b[:m][keep])
            verified[key] = v.near(beta,saved[key])
            trained[key] = design[m:]@beta
    margins = np.column_stack([trained[key] for key in trained])
    return verified,np.c_[a[m:],b[m:],eligible[m:],margins],n[m:]


def forecast(rows,labels,p,file,delta,n):
    default = p[:,labels.index('copula998')]
    a,b,ok = delta[:,:3].T
    v.near(a,p[:,[labels.index(k) for k in ('core974L','grid974L','boost974L')]].mean(1))
    v.near(b,p[:,[labels.index(k) for k in ('direct891','grid974')]].mean(1))
    rows_out = []
    for i,name in enumerate(NAMES):
        margin = delta[:,3+min(i,5)]
        rows_out.append(switch(default,a,b,ok,margin,name[:-4]))
    with np.load(file) as predictions:
        estimates = predictions['values']
        np.testing.assert_array_equal(rows.center,predictions['ids'])
        np.testing.assert_array_equal(n,predictions['donors'])
        np.testing.assert_array_equal(ok,predictions['supported'])
        assert predictions['names'].tolist()==NAMES
        v.near(a,predictions['proxy'])
        v.near(b,predictions['challenger'])
        v.near(delta[:,-1],predictions['margin'])
        gap = v.near(estimates,np.column_stack(rows_out))
    decision = np.where(ok,1+(estimates[:,-1]!=default).astype(int),0)
    changed = decision==2
    check = dict(gap=gap,changes=int(changed.sum()),eligible=int(ok.sum()),
                 mean_adjustment=float(np.mean(abs(estimates[changed,-1]-default[changed]))) if changed.any() else 0.)
    return np.column_stack([p,estimates]),decision,check


def panel_check(old,saved,report,tags,w,points,best,labels,bank,coverage):
    names,members,groups = bank
    keys = KEYS
    picks = saved['winners']
    assert len(names)==len(points) and saved['names'].tolist()==names
    point_gap = v.near(points,saved['mae'])
    prior_gap = v.near(old['mae'],points[:len(old['mae'])])
    assert old['names'].tolist()==names[:len(old['mae'])]
    assert tags==saved['omissions'].tolist() and len(w)==len(picks)
    fixed_keys = ['previous_winner','expanded_winner']
    fixed = picks[0,[1,0]].tolist()
    for study in [998,992,988,984,979,'974L',974,968,956,951,946]:
        fixed_keys.append('winner'+str(study) if study in (998,992,988) else 'previous'+str(study))
        fixed.append(picks[0,2*len(fixed_keys)-3])
    fixed_keys += ['challenger','endpoint','leaderFF','leaderFG','anchor','coverage']
    fixed.extend(names.index(k) for k in ['direct891+grid974','linear979+uncorrected979','old231.dose_ordered+geometry951','pair891+pool933',
                                         'no_noise897+raw906',coverage])
    individual = ['nci','recovery','susceptibility897','raw906','heterogeneity906','factors921',
                  'contextual933',*labels[309:335],*earlier.GRID,*labels[663:-1]]
    fixed_keys += individual
    fixed.extend(names.index(k) for k in individual)
    all_keys = keys+fixed_keys
    assert all_keys==list(report['groups'])==saved['groups'].tolist()
    assert len(groups)==len(keys)==best.shape[1]
    return point_gap,prior_gap,fixed,all_keys


def leader_change(gains,nd):
    # Descriptive only. Hold the expanded point leader fixed on all draws.
    delta = gains[:,0]-gains[:,1]
    return dict(point=float(delta[0]),worst=float(delta[1:nd].min()),
                nonpositive=int((delta[1:nd]<=0.).sum()),
                interval=np.quantile(delta[nd:],[.0125,.9875]).tolist())


def recheck(frame,y,p,labels,saved,prior,report,w,points,best,bank,tags,third,coverage,shared):
    names,members,groups = bank
    point_gap,prior_gap,fixed,keys = panel_check(prior,saved,report,tags,w,points,best,labels,
                                              bank,coverage)
    nd = len(tags)
    def errors(ids):
        return np.column_stack([np.abs(p[:,members[i]].mean(1)-y) for i in ids])
    error = errors(fixed+[-1])
    short = w@error
    gains = np.column_stack([best,short[:,:-1]-short[:,[-1]]])
    gap = v.near(gains,saved['gains'])
    additional = {}
    for i in range(0,len(shared),100):
        batch = shared[i:i+100]
        delta = best[:,[1]]-w@(errors(batch)-error[:,[-1]])
        for j,index in enumerate(batch):
            additional[names[index]] = dict(mae=points[index],**v.descriptive(delta[:,j],nd))
    long = np.vstack([b@error for b in v.sampling(frame,third,32768)])
    contrast = long[:,:-1]-long[:,[-1]]
    long_gap = v.near(contrast,saved['fixed_draws'])
    assert report['draws']==len(w)-nd and report['fixed_draws']==len(long)
    assert report['wells']==len(y) and report['pairs']==frame.pair.nunique()
    assert report['rank']==1+int((saved['mae'][:-1]<saved['mae'][-1]).sum())
    v.near(report['mae'],points[-1])
    for j,(k,i) in enumerate(zip(keys,[*saved['winners'][0],*fixed],strict=True)):
        info = report['groups'][k]
        assert info['winner']==names[i]
        v.near([info['mae'],info['gain'],info['pct'],info['worst_deletion']],
               [points[i],gains[0,j],100*gains[0,j]/points[i],gains[1:nd,j].min()])
        assert info['negative']==int((saved['gains'][1:nd,j]<=0.).sum())
        v.limits(info['ci'],gains[nd:,j])
        if j>=len(groups):
            v.limits(info['fixed_ci'],contrast[:,j-len(groups)])
    result = dict(point_gap=point_gap,prior_gap=prior_gap,contrast_gap=gap,fixed_gap=long_gap,
                  draws=len(w)-nd,fixed_draws=len(long),omissions=nd-1,secondary=additional,
                  posthoc=leader_change(gains[:,[keys.index('previous'),keys.index('expanded_winner')]],nd))
    return result


def replay(key,frame,y,p,labels,scores,previous,coverage,chosen,bank,shared):
    file = key+'.npz'
    with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
        current = dict(z)
    with np.load(v.checked(pre.OUT/'scores'/file,previous['files'][file])) as z:
        legacy = dict(z)
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,deleted = v.deletions(frame,third)
    nd = len(tags)
    w = np.empty((nd+2048,len(y)))
    w[:nd] = deleted
    del deleted
    count = nd
    for b in v.sampling(frame,third,2048):
        w[count:count+len(b)] = b
        count += len(b)
    w = w[:count]
    assert tags==legacy['omissions'].tolist()
    names,members,groups = bank
    points,best = parent.recover(frame.pair,y,p,w,members,groups,legacy,current,758)
    checked = recheck(frame,y,p,labels,current,legacy,scores['panels'][key],w,points,best,
                      bank,tags,third,coverage,shared)



    weights = w[0]
    prior_winner = members[current['winners'][0,1]]
    losses = dict(nominee=abs(y-p[:,-1]),prior=abs(y-p[:,prior_winner].mean(1)),
                  copula=abs(y-p[:,labels.index('copula998')]),
                  challenger=abs(y-p[:,[labels.index('direct891'),labels.index('grid974')]].mean(1)))
    parts = {}
    for j,label in enumerate(('ineligible','unchanged','changed')):
        mask = chosen==j
        mass = weights*mask
        parts[label] = dict(wells=int(mask.sum()),mass=float(mass.sum()),
                     **{k:float(mass@x) for k,x in losses.items()})
    for k,index in [('nominee',-1),('prior',current['winners'][0,1]),('copula',names.index('copula998')),
                    ('challenger',names.index('direct891+grid974'))]:
        v.near(sum(item[k] for item in parts.values()),points[index])
    print('Replayed',key,checked['contrast_gap'],flush=True)
    return dict(**checked,parts=parts)


def main(issue_pin,score_pin):
    assert __debug__
    root = pre.OUT
    v.checked(root/'SHA256SUMS','577424c408cad5dbce233cf617f4c23685f91064a779610ab34dbe74b64a77d7')
    review = json.loads(v.checked(root/'verification.json',
          'b98dc2c98de3d9f3ccde0368f5f37820f05551dc90ddd76206b652c5289641f7').read_text())
    assert review['scores']==PRIOR and review['issued']==ISSUED
    v.checked(Path(pre.__file__),review['reviewer'])
    previous = json.loads(v.checked(root/'scores/summary.json',PRIOR).read_text())
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issuer = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    assert scores['study']==issuer['study']==1008 and scores['issued']==issue_pin
    assert issuer['gate']==GATE and issuer['review']==CHECK
    assert scores['previous']==PRIOR and issuer['parent']==ISSUED
    assert scores['outcomes']==v.PINS['nci_unmeasured_scored']
    assert issuer['history']==earlier.audit.audit.ARCHIVE and issuer['plan']==scores['plan']
    v.checked(Path('scripts/systems_growth_absence.py'),issuer['code'])
    v.checked(Path('scripts/systems_growth_absence_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_absence_plan.md'),issuer['plan'])
    scores_by_site = []
    for site in ('FF','FG'):
        file = site+'_date.npz'
        with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
            scores_by_site.append(z['mae'])
    shared = v.common_points(*scores_by_site,*(min(x[:94717]) for x in scores_by_site))
    print('Joint point improvements',len(shared),flush=True)
    record = dict(study=1008,issued=issue_pin,scores=score_pin,panels={},forecasts={},
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    outputs = {k:v.checked(OUT/'issued'/k,h) for k,h in issuer['files'].items()}
    packets = []
    pin = ISSUED
    for folder in [root/'issued',pre.pre.OUT/'issued',pre.pre.pre.OUT/'issued',pre.pre.pre.pre.OUT/'issued',pre.pre.pre.pre.pre.OUT/'issued',parent.OUT/'issued',earlier.OUT/'linked/issued',earlier.OUT/'issued',earlier.audit.OUT/'issued']:
        issued = json.loads(v.checked(folder/'issued.json',pin).read_text())
        packets.append({k:v.checked(folder/k,h) for k,h in issued['files'].items()})
        pin = issued['parent']
    assert pin==earlier.audit.PARENT
    older = earlier.audit.chain(pin)
    summary,delta,counts = training(outputs,packets,older)
    record['training'] = summary
    for site in ('FG','FF'):
        file = site+'.npz'
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        labels,p = earlier.audit.estimates(site,rows,older,packets[8])
        for files in reversed(packets[:8]):
            with np.load(files[file]) as z:
                np.testing.assert_array_equal(rows.center,z['ids'])
                p = np.column_stack([p,z['values']])
                labels.extend(z['names'].tolist())
        segment = slice(0,11187) if site=='FF' else slice(11187,None)
        n = counts[segment]
        p,chosen,check = forecast(rows,labels,p,outputs[file],delta[segment],n)
        record['forecasts'][site] = check
        labels.extend(NAMES)
        bank = registry(labels)
        record['shared'] = [bank[0][i] for i in shared]
        coverage = 'pair891+pool933' if np.median(n)>=30 else 'old231.dose_ordered+geometry951'
        single = rows.pair.isin([k for k,g in rows.groupby('pair') if len(set(g.line))==1]).to_numpy()
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            y = z['values']
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            keep = {'single':single,'multiple':~single}.get(view,np.ones(len(y),bool))
            record['panels'][key] = replay(key,rows[keep],y[keep],p[keep],labels,scores,
                                          previous,coverage,chosen[keep],bank,shared)
    terms = ['matched','copula998','challenger',*NAMES[:-1]]
    for view in ('date','single','multiple'):
        passed = {k:all(g['ci']['0.975'][0]>0 and g['negative']==0
                    for g in (scores['panels'][s+'_'+view]['groups'][k] for s in ('FG','FF')))
                  for k in ('all',*terms)}
        passed['attribution'] = all(passed[k] for k in terms)
        assert passed==scores['passed'][view]
    record['passed'] = scores['passed']
    target = OUT/'verification.json'
    with target.open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')
    print(hashlib.sha256(target.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
