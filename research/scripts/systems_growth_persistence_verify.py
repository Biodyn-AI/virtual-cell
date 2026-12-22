"""1019. Rebuild historical schedules, conditional models and complete score verification."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import softmax
from scripts import systems_growth_gradients_verify as pre

v,parent,earlier = pre.v,pre.parent,pre.earlier
OUT = pre.OUT.with_name('2026-12-19-systems-growth-persistence')
ISSUED = '090e2811f9a19d5e5726e1e10067e36be1ccce98c46bc6fb452d84bcec0605c4'
PRIOR = 'aa645fc491a29d8315b31f3796dbca57adcb4bea9c85a97809beb214d083e66f'
NAMES = ['separate1019','middle1019','historical1019','deviations1019','normal1019',
         'direct1019','pooled1019','ridge1019','tree1019','persistence1019']
KEYS = ['all','previous']+['1012_'+k for k in pre.KEYS]+['singles','controls','matched','new_matched']


def registry(labels):
    base,members,old = pre.registry(labels[:-10])
    first = sorted(members[j][0] for j in old[-4])
    members += [(k,) for k in range(779,788)]
    for j in range(778,788):
        members.extend((i,j) for i in first)
        first.append(j)
    members.append((788,))
    names = ['+'.join(labels[i] for i in row) for row in members]
    def include(pool):
        return np.array([j for j,m in enumerate(members) if pool.issuperset(m)])
    seen = set(first)
    singles = np.array([j for j,m in enumerate(members) if len(m)==1 and m[0] in seen])
    matched = {i for j in old[-2] for i in members[j]}|{778}
    recent = set(range(779,788))
    return names,members,[np.arange(len(names)-1),np.arange(len(base)),*old,
            singles,include(recent),include(matched|recent),include(set(range(784,788)))]


def summarize(source,experiment,date,x):
    days = {}
    for key,(when,*readings) in source.items():
        if key!=experiment and when!=date:
            days.setdefault(when,[]).append(readings)
    if not days:
        return np.zeros(6)
    curves = np.array([a[0] if len(a)==1 else np.median(a,axis=0) for a in days.values()])
    med = np.median(curves,axis=0)
    return np.r_[x-med,med[2]-med[0],len(curves),np.median(abs(curves[:,1]-med[1]))]


def block(site,phase,path,meta,history):
    with np.load(history(site+'_schedule.npz')) as z:
        ids = z['ids']
        order = {k:i for i,k in enumerate(ids[:,1])}
        doses = [list(zip(z[k+'u'],*z[k].T)) for k in ('a','b')]
    with np.load(v.original('nci_unmeasured_issued',phase+'/'+site+'_inputs.npz')) as z:
        support,query = z['training_ids'],z['ids']
        singles = np.vstack([z['x'][:,:6],z['q'][:,:6]])
    records = np.r_[support,query]
    rows = meta.loc[records,['line','first','second','lot1','lot2','experiment','date']]
    curves = {}
    h = np.empty((len(query),2,6))
    for j,key in enumerate(rows.itertuples(index=False,name=None)):
        line,a,b,lot1,lot2,ex,date = key
        for side,(drug,lot) in enumerate(((a,lot1),(b,lot2))):
            signature = (line,drug,lot,*doses[side][order[records[j]]])
            reading = singles[j,3*side:3*side+3]
            if j<len(support):
                record = (date,*reading)
                assert curves.setdefault(signature,{}).setdefault(ex,record)==record
            else:
                h[j-len(support),side] = summarize(curves.get(signature,{}),ex,date,reading)
    with np.load(history(site+'_'+phase+'_history.npz')) as f:
        np.testing.assert_array_equal(f['ids'],query)
        gap = v.near(h,f['matched'])
    swap = (rows['first'].astype(str)>rows.second.astype(str)).to_numpy()[len(support):]
    h[swap] = h[swap][:,::-1]
    cur = singles[len(support):]
    cur[swap] = cur[swap][:,[3,4,5,0,1,2]]
    with np.load(path) as a:
        np.testing.assert_array_equal(a['ids'],query)
        np.testing.assert_array_equal(a['singles'],cur)
    unique = (h[:,:,4]>0).sum(axis=1)
    report = dict(gap=gap,rows=len(h),support=np.bincount(unique,minlength=3).tolist())
    print(site,phase,report,flush=True)
    return h,cur,report


def rebuild(s,h,p,w,mode):
    """Fit the scatter by a square-root weighting and use Schur complements."""
    m = len(w)
    counts,disp = h[:,:,4],h[:,:,5]
    active = counts>0.
    sd = np.hypot(6.,1.4826*disp)*np.sqrt(1.+1./np.where(active,counts,1.))
    x = s.reshape(-1,2,3)
    z = np.arcsinh(h[:,:,:3]/sd[:,:,None])*active[:,:,None]
    both = active[:m].all(1)
    mass = w[both]/w[both].sum()
    a = z[:m][both].reshape(-1,6)
    r = np.r_[3:6,0:3]
    cov = None
    for _ in range(1 if mode=='normal' else 9):
        prob = mass
        if cov is not None:
            white = np.linalg.solve(np.linalg.cholesky(cov),a.T)
            prob = prob*11./(5.+np.sum(white**2,axis=0))
        weighted = np.sqrt(prob[:,None])*a
        moment = weighted.T@weighted
        cov = (moment+moment[r][:,r])/2.+.05*np.eye(6)
    levels = np.arcsinh((100.-x+h[:,:,:3])/25.)
    summary = np.stack([np.log1p(counts)/3.,np.arcsinh(disp/10.)],axis=2)
    raw = [levels,summary]
    if mode=='deviations':
        raw.append(z[:,:,[0,2,1]])
    elif mode!='historical':
        cov2 = cov.copy()
        if mode=='separate':
            cov2[:3,3:] = cov2[3:,:3] = 0.
        terms = np.zeros((len(z),2,4))
        for j in (0,1):
            # Put the current agent first by exchangeability of the fitted law.
            for has_partner in (False,True):
                use = active[:,j]&(active[:,1-j]==has_partner)
                sample = np.column_stack([z[use,j],z[use,1-j]])
                columns = [i for i in ([4] if mode=='middle' else [0,2,3,4,5]) if i<3 or has_partner]
                observed = sample[:,columns]
                inv = np.linalg.inv(cov2[columns][:,columns])
                b = cov2[1,columns]@inv
                mean = observed@b
                variance = cov2[1,1]-b@cov2[columns,1]
                dist = ((observed@inv)*observed).sum(1)
                scale = np.full(len(sample),np.sqrt(variance))
                if mode!='normal':
                    scale *= np.sqrt((5.+dist)/(5.+len(columns)))
                residual = (sample[:,1]-mean)/scale
                short = 5.*residual/(5.+residual**2)
                terms[use,j] = np.column_stack([mean,scale,short,residual-short])
        raw.extend([z[:,:,[0,2]],terms])
    u = np.concatenate(raw,2).clip(-3.,3.)*active[:,:,None]
    swap = s[:,4]>s[:,1]
    tie = s[:,1]==s[:,4]
    u[swap] = u[swap][:,::-1]
    u[tie] = u[tie].mean(1,keepdims=True)
    block = u.reshape(len(s),-1)
    ref = p[:,4:7].sum(1,keepdims=True)/3.
    x = np.column_stack([np.ones(len(s)),(ref-70.)/35.,(p-ref)*.2,np.arcsinh((100.-s)/25.)]).clip(-3.,3.)
    f = np.column_stack([block,block*x[:,[1]],np.where((s[:,[1,4]]>110.).any(1,keepdims=True),block,0.)])
    b = np.zeros((x.shape[1],f.shape[1]))
    if mode!='direct':
        root = np.sqrt(w*active[:m].any(1))[:,None]
        design = np.vstack([root*x[:m],np.sqrt(.001)*np.eye(x.shape[1])[1:]])
        val = np.vstack([root*f[:m],np.zeros((x.shape[1]-1,f.shape[1]))])
        b = np.linalg.lstsq(design,val,rcond=None)[0]
    return cov,b,np.where(active.any(1,keepdims=True),f-x@b,0.)


def stationarity(a,beta,p,y,w,sites,mode):
    delta = a@beta
    ref = p[:,4:7].mean(1)
    if mode=='ridge':
        derivative = a.T@(w*(ref-y+delta))+.03*beta
    else:
        errors = np.column_stack([p[:,4:7],ref])-y[:,None]
        losses,gradients = [],[]
        for site in ('FF','FG'):
            weight = 2.*w*(sites==site)
            for raw in errors.T:
                loss = np.hypot(1.,raw+delta)
                losses.append(weight@(loss-np.hypot(1.,raw)))
                gradients.append(a.T@(weight*(raw+delta)/loss))
        mix = np.ones(8)/8. if mode=='pooled' else softmax(np.array(losses)*50.)
        derivative = mix@np.array(gradients)+.06*beta+.04*a.T@(w*delta)
    gap = float(np.max(np.abs(derivative)))
    assert gap<1.e-7
    return gap


def training(files,packets,older):
    rows,votes,n,singles,y = pre.pre.pre.pre.pre.records(packets[5],older)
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
    directory = v.OLD/('nci_replicates_historical_'+earlier.FEATURE[:12])/'data'
    ledger = v.checked(directory/'historical.sha256',earlier.FEATURE)
    pins = {row[66:]:row[:64] for row in ledger.read_text().splitlines()}
    def history(name):
        key = '2026-12-17-nci-replicates/'+name
        return v.checked(directory/key,pins[key])
    meta = pd.read_pickle(v.original('nci_unmeasured_issued','meta.pkl'))
    parts,readings,coverage = [],[],{}
    for phase in ('development','held'):
        for site in ('FF','FG'):
            panel = site+'_'+phase
            matched,cur,info = block(site,phase,packets[3][panel+'.npz'],meta,history)
            parts.append(matched)
            readings.append(cur)
            coverage[panel] = info
    s,h = np.vstack(readings),np.vstack(parts)
    np.testing.assert_array_equal(np.sort(s[:,1::3],axis=1),singles)
    weight = rows.groupby(['site','pair']).pair.transform('size')*rows.groupby('site').pair.transform('nunique')*2.
    w = 1./weight.to_numpy()
    m = len(y)
    changes,review = [],{}
    with np.load(files['training.npz']) as fit:
        np.testing.assert_array_equal(fit['ids'],rows.center)
        for mode in [name[:-4] for name in NAMES[:-1]]+['full']:
            cov,b,x = rebuild(s,h,p,w,mode)
            info = dict(covariance=v.near(cov,fit['normal' if mode=='normal' else 'cov']),
                        projection=v.near(b,fit['project_'+mode]))
            if mode=='tree':
                d = pre.trees(files['tree.npz'],x[m:])
                d[~(h[m:,:,4]>0).any(1)] = 0.
            else:
                beta = fit['beta_'+mode]
                info['stationarity'] = stationarity(x[:m],beta,p[:m],y,w,rows.site.to_numpy(),mode)
                d = x[m:]@beta
            review[mode] = info
            changes.append(d)
    return dict(folds=counts,sources=coverage,errors=review),np.column_stack([*changes,h[m:,:,4],singles[m:,1]]),n[m:]


def forecast(rows,labels,p,file,delta,n):
    with np.load(file) as predictions:
        estimates = predictions['values']
        np.testing.assert_array_equal(rows.center,predictions['ids'])
        np.testing.assert_array_equal(n,predictions['donors'])
        assert predictions['names'].tolist()==NAMES
        v.near(delta[:,-1],predictions['high'])
        v.near(delta[:,10:12],predictions['dates'])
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
    for study in [1008,1003,998,992,988,984,979,'974L',974,968,956,951,946]:
        fixed_keys.append('winner'+str(study) if study in (1008,1003,998,992,988) else 'previous'+str(study))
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
    points,best = parent.recover(frame.pair,y,p,w,members,groups,legacy,current,778)
    checked = recheck(frame,y,p,labels,current,legacy,scores['panels'][key],w,points,best,
                      bank,tags,third,coverage,shared)
    weights = w[0]
    prior_winner = members[current['winners'][0,1]]
    start = p[:,labels.index('copula998')]
    losses = dict(nominee=abs(y-p[:,-1]),prior=abs(y-p[:,prior_winner].mean(1)),
                  copula=abs(y-start),historical=abs(y-p[:,labels.index('historical1019')]),
                  movement=abs(p[:,-1]-start))
    parts = {}
    for label,mask in [('ordinary',~chosen),('high',chosen),('all',np.ones(len(y),bool))]:
        mass = weights*mask
        parts[label] = dict(wells=int(mask.sum()),mass=float(mass.sum()),
                     **{k:float(mass@x) for k,x in losses.items()})
    for k,index in [('nominee',-1),('prior',current['winners'][0,1]),('copula',names.index('copula998')),
                    ('historical',names.index('historical1019'))]:
        v.near(parts['high'][k]+parts['ordinary'][k],points[index])
    for k in losses:
        v.near(parts['high'][k]+parts['ordinary'][k],parts['all'][k])
    print('Replayed',key,checked['contrast_gap'],flush=True)
    return dict(**checked,parts=parts)


def main(issue_pin,score_pin):
    assert __debug__
    root = pre.OUT
    v.checked(root/'SHA256SUMS','5f4a977d9b4433b3825f6b0ec267db2a5ca8c5ec76c73944b7e1cb99f9371dee')
    review = json.loads(v.checked(root/'verification.json',
          '0fa9be07b1b3b4eb119a585c4a8c87d3ddaac04564bd4ab1aeb61a26404264bc').read_text())
    assert review['scores']==PRIOR and review['issued']==ISSUED
    v.checked(Path(pre.__file__),review['reviewer'])
    previous = json.loads(v.checked(root/'scores/summary.json',PRIOR).read_text())
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issuer = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    assert scores['study']==issuer['study']==1019 and scores['issued']==issue_pin
    assert issuer['replicates']==earlier.FEATURE
    assert issuer['duplicate']=={'FF':False,'FG':False}
    assert scores['previous']==PRIOR and issuer['parent']==ISSUED
    assert scores['outcomes']==v.PINS['nci_unmeasured_scored']
    assert issuer['history']==earlier.audit.audit.ARCHIVE and issuer['plan']==scores['plan']
    v.checked(Path('scripts/systems_growth_persistence.py'),issuer['code'])
    v.checked(Path('scripts/systems_growth_persistence_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_persistence_plan.md'),issuer['plan'])
    scores_by_site = []
    for site in ('FF','FG'):
        file = site+'_date.npz'
        with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
            scores_by_site.append(z['mae'])
    shared = v.common_points(*scores_by_site,*(min(x[:103607]) for x in scores_by_site))
    print('Joint point improvements',len(shared),flush=True)
    record = dict(study=1019,issued=issue_pin,scores=score_pin,panels={},forecasts={},
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    outputs = {k:v.checked(OUT/'issued'/k,h) for k,h in issuer['files'].items()}
    packets = []
    pin = ISSUED
    for folder in [root/'issued',pre.pre.OUT/'issued',pre.pre.pre.OUT/'issued',pre.pre.pre.pre.OUT/'issued',pre.pre.pre.pre.pre.OUT/'issued',pre.pre.pre.pre.pre.pre.OUT/'issued',pre.pre.pre.pre.pre.pre.pre.OUT/'issued',parent.OUT/'issued',earlier.OUT/'linked/issued',earlier.OUT/'issued',earlier.audit.OUT/'issued']:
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
        labels,p = earlier.audit.estimates(site,rows,older,packets[10])
        for files in reversed(packets[:10]):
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
    terms = ['matched','new_matched','copula998','historical1019','deviations1019','separate1019','middle1019']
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
