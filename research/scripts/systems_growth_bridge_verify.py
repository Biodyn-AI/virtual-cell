"""1026. Direct query-by-support comparisons, model calibration and full numerical replay."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scripts import systems_growth_persistence_verify as pre
from scripts import systems_growth_bridge_bound as diagnostic
from scripts.systems_growth_calibration_verify import records

v,parent,earlier = pre.v,pre.parent,pre.earlier
OUT = pre.OUT.with_name('2026-12-19-systems-growth-bridge')
ISSUED = 'ec85e95a54385572cf4b16cb02d5e5d032ace587e730b04077bf85e19b113f3f'
PRIOR = '457c0b73fde7e7ca3f753430735942449cf8aaeca4fee17d831707f3e5c02247'
NAMES = ['timeless1026','uniform1026','rawpair1026','meanvote1026','daily1026',
         'direct1026','pooled1026','ridge1026','tree1026','bridge1026']
KEYS = ['all','previous']+['1019_'+k for k in pre.KEYS]+['singles','controls','matched','new_matched']


def direct(frame,n):
    """Use explicit query–support weight matrices within each line, in batches."""
    readings = frame[['a0','a1','a2','b0','b1','b2']].to_numpy().reshape(-1,2,3).copy()
    a,b = readings[:,:,1].T
    independent = np.where((a<0.)|(b<0.),np.minimum(a,b),
                           a.clip(max=100.)*b.clip(max=100.)/100.)
    offset = ((independent+50.)/50.).clip(0,3)
    weights = np.zeros((len(offset),4))
    np.add.at(weights,(np.arange(len(offset)),offset.astype(int)),1.-offset%1)
    np.add.at(weights,(np.arange(len(offset)),np.ceil(offset).astype(int)),offset%1)
    high = ((np.maximum(a,b)-90.)/25.).clip(0.,1.)
    flank = (np.max(abs(np.diff(readings,n=2,axis=-1)),axis=(1,2))/40.).clip(0.,1.)
    # Each kernel can be evaluated directly as the product of three inner products.
    first,second = frame['first'].astype(str).to_numpy(),frame.second.astype(str).to_numpy()
    swap = first>second
    left,right = frame.dose_a.to_numpy(),frame.dose_b.to_numpy()
    key = pd.MultiIndex.from_arrays([np.where(swap,second,first),np.where(swap,first,second),
                    np.where(swap,right,left),np.where(swap,left,right)])[:n]
    raw = frame.response.to_numpy()[:n]-independent[:n]
    centered = raw.copy()
    for pos in pd.Series(raw).groupby(key).indices.values():
        centered[pos] -= np.median(raw[pos])
    def vote(z):
        return np.column_stack([np.clip(z,-45.,45.)/15.,*[z>k for k in (-20,-8,0,8,20)]])
    targets = {'':vote(centered),'uniform':vote(centered),'rawpair':vote(raw)}
    dates = pd.factorize(frame.date)[0]
    output = {mode+k:np.zeros((len(frame)-n,6)) for mode in targets for k in ('line','day')}
    output['counts'] = np.zeros(len(frame)-n,int)
    for indices in frame.groupby('line').indices.values():
        i = indices[indices<n]
        test = indices[indices>=n]
        for j in np.array_split(test,1+len(test)//200):
            match = dates[j,None]==dates[i]
            w = weights[j]@weights[i].T
            for prob in (high,flank):
                w *= prob[j,None]*prob[i]+(1.-prob[j,None])*(1.-prob[i])
            w = .1+.9*w
            output['counts'][j-n] = match.sum(1)
            for mode,value in targets.items():
                similarity = np.ones_like(w) if mode=='uniform' else w
                for name,kernel in [('line',similarity),('day',similarity*match)]:
                    output[mode+name][j-n] = kernel@value[i]/(kernel.sum(1,keepdims=True)+5.)
    readings[swap] = readings[swap,::-1]
    return output,readings[n:].reshape(-1,6)


def support(site,phase):
    frame = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl')).set_index('center',drop=False)
    assert frame.loc[frame.newplate,'response'].isna().all()
    with np.load(v.original('nci_unmeasured_issued',phase+'/'+site+'_inputs.npz')) as z:
        a,b = frame.loc[z['training_ids']],frame.loc[z['ids']]
        np.testing.assert_array_equal(a.response,z['y'])
    assert not a.newplate.any() and (b.newplate==(phase=='held')).all()
    for cols in [['line','pair'],['experiment','plate']]:
        assert set(map(tuple,a[cols].values)).isdisjoint(map(tuple,b[cols].values))
    wells = ['center']+['r'+str(j) for j in range(8)]
    assert set(a[wells].values.ravel()).isdisjoint(b[wells].values.ravel())
    return direct(pd.concat([a,b],ignore_index=True),len(a))


def rebuild(s,h,p,w,mode):
    name = mode if mode in ('uniform','rawpair') else ''
    x,y = h[name+'line'],h[name+'day']
    if mode=='timeless':
        block = x
    elif mode=='daily':
        block = y
    else:
        changes = np.where(h['counts'][:,None]>0,y-x,0.)
        block = np.column_stack([x,changes])
        if mode=='meanvote':
            block = block[:,::6]
    block = 5.*block
    ref = p[:,4:7].sum(1,keepdims=True)/3.
    x = np.column_stack([np.ones(len(s)),(ref-70.)/35.,(p-ref)*.2,np.arcsinh((100.-s)/25.)]).clip(-3.,3.)
    f = np.column_stack([block,block*x[:,[1]],np.where((s[:,[1,4]]>110.).any(1,keepdims=True),block,0.)])
    b = np.zeros((x.shape[1],f.shape[1]))
    if mode!='direct':
        root = np.sqrt(w)[:,None]
        design = np.vstack([root*x[:len(w)],np.sqrt(.001)*np.eye(x.shape[1])[1:]])
        val = np.vstack([root*f[:len(w)],np.zeros((x.shape[1]-1,f.shape[1]))])
        b = np.linalg.lstsq(design,val,rcond=None)[0]
    return b,f-x@b


def registry(labels):
    base,members,old = pre.registry(labels[:-10])
    first = sorted(members[j][0] for j in old[-4])
    members += [(k,) for k in range(789,798)]
    for j in range(788,798):
        members.extend((i,j) for i in first)
        first.append(j)
    members.append((798,))
    names = ['+'.join(labels[i] for i in row) for row in members]
    def include(pool):
        return np.array([j for j,m in enumerate(members) if pool.issuperset(m)])
    seen = set(first)
    singles = np.array([j for j,m in enumerate(members) if len(m)==1 and m[0] in seen])
    matched = {i for j in old[-2] for i in members[j]}|{788}
    recent = set(range(789,798))
    return names,members,[np.arange(len(names)-1),np.arange(len(base)),*old,
            singles,include(recent),include(matched|recent),include(set(range(794,798)))]


def training(files,packets,older):
    rows,votes,n,singles,y = records(packets[5],older)
    split = earlier.linked_folds(rows)
    estimates = [votes]
    counts = {}
    for label,idx in [('linked',8),('original',9)]:
        held = np.zeros(len(rows),int)
        counts[label] = []
        with np.load(packets[idx]['training.npz']) as fit:
            np.testing.assert_array_equal(rows.center,fit['ids'])
            for k in range(4):
                a,b = (np.flatnonzero(split!=k),np.flatnonzero(split==k)) if idx==8 else earlier.indices(rows,k)
                np.testing.assert_array_equal(a,fit['train'+str(k)])
                np.testing.assert_array_equal(b,fit['validation'+str(k)])
                train,test = rows.iloc[a],rows.iloc[b]
                assert set(train.pair).isdisjoint(test.pair)
                assert set(zip(train.site,train.experiment,train.plate)).isdisjoint(
                                zip(test.site,test.experiment,test.plate))
                held[b] += 1
                counts[label].append([len(a),len(b)])
            np.testing.assert_array_equal(held,1)
            estimates.append(np.vstack([fit['pred'][:len(y)],fit['receiving'].mean(axis=0)]))
    p = np.column_stack(estimates)
    with np.load(packets[4]['training.npz']) as z:
        np.testing.assert_array_equal(z['ids'],rows.center)
        v.near(p,z['p'])

    parts,readings,coverage = [],[],{}
    for phase in ('development','held'):
        for site in ('FF','FG'):
            measured,canonical = support(site,phase)
            parts.append(measured)
            readings.append(canonical)
            key = site+'_'+phase
            coverage[key] = dict(wells=len(canonical),matched=int((measured['counts']>0).sum()))
            print(key,coverage[key],flush=True)
    s = np.vstack(readings)
    h = {k:np.concatenate([z[k] for z in parts]) for k in parts[0]}
    np.testing.assert_array_equal(np.sort(s[:,1::3],axis=1),singles)
    weight = rows.groupby(['site','pair']).pair.transform('size')*rows.groupby('site').pair.transform('nunique')*2.
    w = 1./weight.to_numpy()
    m = len(y)
    changes,review = [],{}
    with np.load(files['training.npz']) as fit:
        np.testing.assert_array_equal(fit['ids'],rows.center)
        gaps = {k:v.near(h[k],fit[k]) for k in h}
        for mode in [name[:-4] for name in NAMES[:-1]]+['full']:
            b,x = rebuild(s,h,p,w,mode)
            info = dict(projection=v.near(b,fit['project_'+mode]))
            if mode=='tree':
                d = pre.pre.trees(files['tree.npz'],x[m:])
            else:
                beta = fit['beta_'+mode]
                info['stationarity'] = pre.stationarity(x[:m],beta,p[:m],y,w,rows.site.to_numpy(),mode)
                d = x[m:]@beta
            review[mode] = info
            changes.append(d)
    return dict(folds=counts,sources=coverage,errors=review,pooling=gaps),np.column_stack([*changes,h['counts'][m:],singles[m:,1]]),n[m:]


def forecast(rows,labels,p,file,delta,n):
    with np.load(file) as predictions:
        estimates = predictions['values']
        np.testing.assert_array_equal(rows.center,predictions['ids'])
        np.testing.assert_array_equal(n,predictions['donors'])
        assert predictions['names'].tolist()==NAMES
        v.near(delta[:,-1],predictions['high'])
        v.near(delta[:,10],predictions['dates'])
        gap = v.near(delta[:,:10]+p[:,[labels.index('copula998')]],estimates)
    p = np.column_stack([p,estimates])
    line = p[0,:-1]
    contenders = np.argwhere(abs(line[:,None]+line[None,:]-2.*p[0,-1])<2.e-10)
    assert all(abs(p[:,i]+p[:,j]-2.*p[:,-1]).max()>=2.e-10 for i,j in contenders)
    return p,delta[:,-1]>110.,dict(gap=gap,duplicates=False)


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
    for study in [1012,1008,1003,998,992,988,984,979,'974L',974,968,956,951,946]:
        fixed_keys.append('winner'+str(study) if study in (1012,1008,1003,998,992,988) else 'previous'+str(study))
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
                  posthoc=pre.leader_change(gains[:,[keys.index('previous'),keys.index('expanded_winner')]],nd))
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
    points,best = parent.recover(frame.pair,y,p,w,members,groups,legacy,current,788)
    checked = recheck(frame,y,p,labels,current,legacy,scores['panels'][key],w,points,best,
                      bank,tags,third,coverage,shared)
    weights = w[0]
    prior_winner = members[current['winners'][0,1]]
    start = p[:,labels.index('copula998')]
    losses = dict(nominee=abs(y-p[:,-1]),prior=abs(y-p[:,prior_winner].mean(1)),
                  copula=abs(y-start),timeless=abs(y-p[:,labels.index('timeless1026')]),
                  movement=abs(p[:,-1]-start))
    parts = {}
    for label,mask in [('ordinary',~chosen),('high',chosen),('all',np.ones(len(y),bool))]:
        mass = weights*mask
        parts[label] = dict(wells=int(mask.sum()),mass=float(mass.sum()),
                     **{k:float(mass@x) for k,x in losses.items()})
    for k,index in [('nominee',-1),('prior',current['winners'][0,1]),('copula',names.index('copula998')),
                    ('timeless',names.index('timeless1026'))]:
        v.near(parts['high'][k]+parts['ordinary'][k],points[index])
    for k in losses:
        v.near(parts['high'][k]+parts['ordinary'][k],parts['all'][k])
    if key.endswith('_date'):
        # Descriptive only. Every lab can pick its own real-valued intercept
        # and signed coefficients in this mathematical lower bound.
        bound = diagnostic.check(y,start,p[:,-10:],frame.pair)
        bound['prior_upper'] = diagnostic.upper(y,p[:,prior_winner],frame.pair)
        v.near(bound['prior_upper'],parts['all']['prior'])
        bound['movement'] = dict(zip(NAMES,weights@abs(p[:,-10:]-start[:,None]),strict=True))
        bound['unavoidable_gap'] = bound['mae_lower']-bound['prior_upper']
        checked['posthoc_bound'] = bound
        print('Post hoc bound',key,bound,flush=True)
    print('Replayed',key,checked['contrast_gap'],flush=True)
    return dict(**checked,parts=parts)


def main(issue_pin,score_pin):
    assert __debug__
    root = pre.OUT
    v.checked(root/'SHA256SUMS','2835381001c33fe2ea3ad522561ca2d9b627c803c75bd145079bd5a562f555cb')
    review = json.loads(v.checked(root/'verification.json',
          '6205e340bb866e7fac5dddb6d60742ca7c71491315934722bc95a630892d4ebf').read_text())
    assert review['scores']==PRIOR and review['issued']==ISSUED
    v.checked(Path(pre.__file__),review['reviewer'])
    previous = json.loads(v.checked(root/'scores/summary.json',PRIOR).read_text())
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issuer = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    assert scores['study']==issuer['study']==1026 and scores['issued']==issue_pin
    assert issuer['roster']==v.PINS['nci_unmeasured_issued']
    assert issuer['duplicate']=={'FF':False,'FG':False}
    assert scores['previous']==PRIOR and issuer['parent']==ISSUED
    assert scores['outcomes']==v.PINS['nci_unmeasured_scored']
    assert issuer['history']==earlier.audit.audit.ARCHIVE and issuer['plan']==scores['plan']
    v.checked(Path('scripts/systems_growth_bridge.py'),issuer['code'])
    v.checked(Path('scripts/systems_growth_bridge_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_bridge_plan.md'),issuer['plan'])
    scores_by_site = []
    for site in ('FF','FG'):
        file = site+'_date.npz'
        with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
            scores_by_site.append(z['mae'])
    shared = v.common_points(*scores_by_site,*(min(x[:108202]) for x in scores_by_site))
    print('Joint point improvements',len(shared),flush=True)
    record = dict(study=1026,issued=issue_pin,scores=score_pin,panels={},forecasts={},
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  diagnostic=hashlib.sha256(Path(diagnostic.__file__).read_bytes()).hexdigest())
    outputs = {k:v.checked(OUT/'issued'/k,h) for k,h in issuer['files'].items()}
    packets = []
    pin = ISSUED
    chain = []
    verifier = pre
    for _ in range(7):
        chain.append(verifier.OUT/'issued')
        verifier = verifier.pre
    for folder in [*chain,verifier.OUT/'issued',parent.OUT/'issued',earlier.OUT/'linked/issued',earlier.OUT/'issued',earlier.audit.OUT/'issued']:
        issued = json.loads(v.checked(folder/'issued.json',pin).read_text())
        packets.append({k:v.checked(folder/k,h) for k,h in issued['files'].items()})
        pin = issued['parent']
    assert pin==earlier.audit.PARENT
    older = earlier.audit.chain(pin)
    summary,delta,counts = training(outputs,packets[1:],older)
    record['training'] = summary
    for site in ('FG','FF'):
        file = site+'.npz'
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        labels,p = earlier.audit.estimates(site,rows,older,packets[11])
        for files in reversed(packets[:11]):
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
    terms = ['matched','new_matched','copula998','timeless1026','uniform1026','rawpair1026','meanvote1026']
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
