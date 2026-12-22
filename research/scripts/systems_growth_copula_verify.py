"""998. Replay from the historical manifests, using separate ranks and precision matrices."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import erf,erfinv
from scripts import systems_growth_calibration_verify as pre
from scripts.systems_growth_heterogeneity_verify import folds
from scripts.systems_growth_geometry_verify import historical

v,parent,earlier = pre.v,pre.parent,pre.earlier
OUT = pre.OUT.with_name('2026-12-19-systems-growth-copula')
ISSUED = 'c751b931a9f3a17dee574a6946750e69ff56dbb87aba22572a7ca2e824bacb13'
PRIOR = '934425c6df6b4349d5c4355ec424d6448921c975be059519ee46c507be577b25'
NAMES = ['local998','shared998','metric998','center998','margins998','direct998',
         'displaced998','raw998','excess998','copula998']
KEYS = ['all','previous']+['992_'+k for k in pre.KEYS]+['singles','controls','matched','new_matched']


def registry(labels):
    base,members,old = pre.registry(labels[:-10])
    first = sorted(members[j][0] for j in old[-4])
    members += [(k,) for k in range(739,748)]
    for j in range(738,748):
        members.extend((i,j) for i in first)
        first.append(j)
    members.append((748,))
    names = ['+'.join(labels[i] for i in row) for row in members]
    def include(pool):
        return np.array([j for j,m in enumerate(members) if pool.issuperset(m)])
    seen = set(first)
    singles = np.array([j for j,m in enumerate(members) if len(m)==1 and m[0] in seen])
    matched = {i for j in old[-2] for i in members[j]}|{738}
    recent = set(range(739,748))
    return names,members,[np.arange(len(names)-1),np.arange(len(base)),*old,
            singles,include(recent),include(matched|recent),include(recent)]


def moments(d):
    # Tied midranks via signed differences. A cycled response moves its ranks.
    diff = np.sign(d[:,None]-d[None,:]).sum(1)
    normal = np.sqrt(2.)*erfinv(diff/len(d))
    raw = (d-d.mean(0))/np.maximum(np.std(d,axis=0),1.)
    rotated = normal.copy()
    rotated[:,6:] = normal[np.arange(len(d))-1,6:]
    basis = np.stack([normal,raw,rotated])
    return np.einsum('ijk,ijl->ikl',basis,basis)/len(d)


def predict(d,q,shared):
    n = len(d)
    m = moments(d)
    combined = shared+n/(n+24.)*(m-shared)
    c = np.stack([combined[0],m[0],shared[0],combined[1],combined[2]])
    # Independently solve the conditional Gaussian in precision form.
    precision = np.linalg.inv(c+.1*np.eye(24))
    reg = -np.linalg.solve(precision[:,6:,6:],precision[:,6:,:6])
    signs = np.sign(q[:,None,:]-d[None,:,:6])
    z = np.sqrt(2.)*erfinv(signs.sum(1)/(n+1.))
    latent = z@reg.transpose(0,2,1)
    pct = .5*(1.+erf(latent/np.sqrt(2.)))
    estimated = np.empty_like(pct)
    for col in range(18):
        estimated[:,:,col] = np.interp(pct[:,:,col],np.linspace(0.,1.,n),np.sort(d[:,col+6]))
    sd = d.std(0).clip(min=1.)
    level = d.mean(0)
    linear = ((q-level[:6])/sd[:6])@reg[3].T
    estimated[3] = linear*sd[6:]+level[6:]
    return estimated-np.quantile(d[:,6:],.5,axis=0)


def middle(groups):
    # Median by explicit order statistics, including the floating-point
    # arithmetic used for ties. Linear interpolation can round differently.
    lo = groups.quantile(.5,interpolation='lower')
    hi = groups.quantile(.5,interpolation='higher')
    return (lo+hi)*.5


def rebuild(hist,q,grids,ref):
    n = len(hist)
    frame = pd.concat([hist,q],ignore_index=True)
    split = folds(hist,q)
    x = frame[['a0','a1','a2','b0','b1','b2']].to_numpy(dtype=float)
    a,b = frame[['first','second']].astype(str).to_numpy().T
    rev = a>b
    x[rev] = x[rev][:,[3,4,5,0,1,2]]
    angle = rev[:n]
    grids[angle] = grids[angle].transpose(0,2,1)
    g = np.minimum(x[:,:3,None],x[:,None,3:])
    prod = np.minimum(100.,x[:,:3,None])*np.minimum(100.,x[:,None,3:])/100.
    g[g>=0] = prod[g>=0]
    # Explicit tuples avoid relying on the original integer group codes.
    left,right = frame.dose_a.to_numpy(),frame.dose_b.to_numpy()
    keys = list(zip(np.where(rev,b,a),np.where(rev,a,b),np.where(rev,right,left),np.where(rev,left,right)))
    ids = {key:i for i,key in enumerate(dict.fromkeys(keys))}
    group = np.array([ids[key] for key in keys])
    donors = pd.DataFrame(np.c_[x[:n],grids.reshape(n,9),(grids-g[:n]).reshape(n,9)])
    med = middle(donors.groupby([group[:n],hist.line.to_numpy()]))
    sets = med.groupby(level=0).indices
    block = med.to_numpy()
    owner = dict(zip(group,split))
    assert all(owner[k]==f for k,f in zip(group,split))
    matrices = {key:moments(block[idx]) for key,idx in sets.items() if len(idx)>=3}
    priors = [np.mean([mat for key,mat in matrices.items() if owner[key]!=k],axis=0)
              for k in range(4)]
    counts = np.asarray([len(sets.get(key,())) for key in group[n:]])
    features = np.zeros((5,len(q),20))
    for key,j in pd.Series(group[n:]).groupby(group[n:]).indices.items():
        if counts[j[0]]<3:
            continue
        d = block[sets[key]]
        features[:,j,:18] = predict(d,x[n+j],priors[owner[key]])
        center = np.quantile(d[:,[10,19]],.5,axis=0)
        features[:,j,18:] = center+np.column_stack([-ref[j],g[n+j,1,1]-ref[j]])
    return x[n:],counts,features


def verify_blocks(site,phase,path,ref):
    full = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl'))
    source = full[~full.newplate]
    assert full.loc[full.newplate,'response'].isna().all()
    if phase=='development':
        labels = source.experiment+'/'+source.plate
        held = labels.map({label:int(hashlib.sha256(
                ('nci-archive-design-'+label).encode()).hexdigest()[:16],16)%6==0 for label in labels.unique()})
        hist = source[~held]
        seen = set(zip(hist.line,hist.pair))
        query = source[held & ~np.array([k in seen for k in zip(source.line,source.pair)])]
    else:
        hist,query = source,full[full.newplate]
    for keys in [('experiment','plate'),('line','pair')]:
        assert set(hist[list(keys)].itertuples(index=False,name=None)).isdisjoint(
            query[list(keys)].itertuples(index=False,name=None))
    columns = ['r'+str(i) for i in range(4)]+['center']+['r'+str(i) for i in range(4,8)]
    assert set(hist[columns].to_numpy().ravel()).isdisjoint(query[columns].to_numpy().ravel())
    with np.load(historical(site,'history')) as f:
        np.testing.assert_array_equal(f['ids'].reshape(-1,9),source[columns])
        grids = f['growth'][pd.Index(source.center).get_indexer(hist.center)]
        np.testing.assert_array_equal(grids[:,1,1],hist.response)
    x,n,features = rebuild(hist,query,grids,ref[:len(query)])
    with np.load(path) as z:
        np.testing.assert_array_equal(z['support'],hist.center)
        np.testing.assert_array_equal(z['ids'],query.center)
        np.testing.assert_array_equal(z['singles'],x)
        np.testing.assert_array_equal(z['donors'],n)
        gap = v.near(features,z['blocks'])
    print('Rebuilt',site,phase,gap,flush=True)
    return x,n,features,dict(gap=gap,rows=len(query),supported=int((n>=3).sum()))


def fit_check(mode,a,p,singles,n,w,site,errors,b,beta):
    ref = np.mean(p[:,4:7],axis=1)
    use = dict(center=[4,13,18,19],margins=[18,19],raw=[*range(9),18],excess=[*range(9,18),19])
    first = np.clip(a[:,use.get(mode,range(20))],-30.,30.)/10.
    level = (ref-70.)/35.
    x = np.concatenate([first,np.clip(level,-2.,2.)[:,None]*first,first*(n/60.)[:,None]],axis=1)
    z = np.c_[np.ones(len(n)),level,(p-ref[:,None])*.2,np.arcsinh((100.-singles)*.04)].clip(-3,3)
    m = len(w)
    # Independent least squares on augmented rows. Never project using target values.
    if mode=='direct':
        beta0 = np.zeros_like(b)
    else:
        weight = np.sqrt(w*(n[:m]>=3))[:,None]
        design = np.vstack([z[:m]*weight,np.sqrt(.001)*np.eye(z.shape[1])[1:]])
        rhs = np.vstack([x[:m]*weight,np.zeros((z.shape[1]-1,x.shape[1]))])
        beta0 = np.linalg.lstsq(design,rhs,rcond=None)[0]
    gap = v.near(beta0,b)
    x -= z@beta0
    x[n<3] = 0.
    gradient,h,change = earlier.derivatives(x[:m],errors,w,site,True,beta)
    err = float(abs(gradient).max())
    assert err<1.e-7 and np.linalg.eigvalsh(h).min()>.05999
    return x[m:]@beta,dict(ridge_gap=gap,gradient=err,training_changes=change.tolist())


def training(files,packets,older):
    rows,votes,counts,_,y = pre.records(packets[1],older)
    arms = [votes]
    split = earlier.linked_folds(rows)
    for index in (4,5):
        with np.load(packets[index]['training.npz']) as fit:
            np.testing.assert_array_equal(rows.center,fit['ids'])
            for k in range(4):
                a,b = (np.flatnonzero(split!=k),np.flatnonzero(split==k)) if index==4 else earlier.indices(rows,k)
                np.testing.assert_array_equal(a,fit['train'+str(k)])
                np.testing.assert_array_equal(b,fit['validation'+str(k)])
            arms.append(np.vstack([fit['pred'][:len(y)],fit['receiving'].mean(axis=0)]))
    p = np.column_stack(arms)
    with np.load(packets[0]['training.npz']) as prior:
        v.near(p,prior['p'])
    ref = np.mean(arms[1],axis=1)
    x,n,terms = [],[],[]
    verified = {}
    seen = 0
    for phase in ('development','held'):
        for site in ('FF','FG'):
            key = site+'_'+phase
            a,b,c,verified[key] = verify_blocks(site,phase,files[key+'.npz'],ref[seen:])
            x.append(a)
            n.append(b)
            terms.append(c)
            seen += len(a)
    x,n,terms = np.vstack(x),np.concatenate(n),np.concatenate(terms,axis=1)
    np.testing.assert_array_equal(n,counts)
    w = 1./rows.groupby(['site','pair']).pair.transform(len).to_numpy()
    for site in ('FF','FG'):
        mask = rows.site==site
        w[mask] *= .5/w[mask].sum()
    errors = np.c_[arms[1][:len(y)],ref[:len(y)]]-y[:,None]
    updates = []
    with np.load(files['training.npz']) as saved:
        np.testing.assert_array_equal(rows.center,saved['ids'])
        for name in NAMES:
            mode = name[:-3] if name!='copula998' else 'full'
            index = dict(local=1,shared=2,metric=3,displaced=4).get(mode,0)
            delta,verified[mode] = fit_check(mode,terms[index],p,x,n,w,rows.site.to_numpy()=='FG',
                                      errors,saved['ridge_'+mode],saved['beta_'+mode])
            updates.append(delta)
    return verified,np.column_stack(updates),n[len(y):]


def forecast(rows,labels,p,file,delta,donors):
    a = p[:,labels.index('low979')]
    b = p[:,[labels.index('linear979'),labels.index('uncorrected979')]].mean(1)
    initial = .5*(a+b)
    np.testing.assert_array_equal(initial,p[:,labels.index('midpoint992')])
    with np.load(file) as predictions:
        values = predictions['values']
        np.testing.assert_array_equal(rows.center,predictions['ids'])
        np.testing.assert_array_equal(donors,predictions['donors'])
        assert predictions['names'].tolist()==NAMES
        gap = v.near(values,initial[:,None]+delta)
    projected = np.median(np.column_stack([a,b,values[:,-1]]),axis=1)
    chosen = np.where(donors<3,0,np.where(projected==values[:,-1],1,2))
    check = dict(gap=gap,mean_absolute_update=float(np.mean(abs(delta[:,-1]))))
    return np.column_stack([p,values]),np.c_[chosen,projected],check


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
    for study in [988,984,979,'974L',974,968,956,951,946]:
        fixed_keys.append('winner988' if study==988 else 'previous'+str(study))
        fixed.append(picks[0,2*len(fixed_keys)-3])
    fixed_keys += ['endpoint','leaderFF','leaderFG','anchor','coverage']
    fixed.extend(names.index(k) for k in ['linear979+uncorrected979','old231.dose_ordered+geometry951','pair891+pool933',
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
    points,best = parent.recover(frame.pair,y,p,w,members,groups,legacy,current,738)
    checked = recheck(frame,y,p,labels,current,legacy,scores['panels'][key],w,points,best,
                      bank,tags,third,coverage,shared)

    classes,projected = chosen.T
    weights = w[0]
    prior_winner = members[current['winners'][0,1]]
    losses = dict(nominee=abs(y-p[:,-1]),projected=abs(y-projected),
                  prior=abs(y-p[:,prior_winner].mean(1)),midpoint=abs(y-p[:,labels.index('midpoint992')]),
                  calibration=abs(y-p[:,labels.index('calibration992')]))
    parts = {}
    for code,label in enumerate(('unsupported','inside','outside')):
        mask = classes==code
        mass = weights*mask
        parts[label] = dict(wells=int(mask.sum()),mass=float(mass.sum()),
                     **{k:float(mass@x) for k,x in losses.items()})
    for k,index in [('nominee',-1),('prior',current['winners'][0,1]),('midpoint',names.index('midpoint992')),
                    ('calibration',names.index('calibration992'))]:
        v.near(sum(item[k] for item in parts.values()),points[index])
    print('Replayed',key,checked['contrast_gap'],flush=True)
    return dict(**checked,parts=parts)


def main(issue_pin,score_pin):
    assert __debug__
    root = pre.OUT
    v.checked(root/'SHA256SUMS','e1550c20d844e5b4fa8dec29341780ee39293f066981e14cf40dc4cff576642d')
    review = json.loads(v.checked(root/'verification.json',
          'a2abe645b6e19bf60774fb86dce9cc0e8c873808f68e7516fa4a1eec1f7ba5b4').read_text())
    assert review['scores']==PRIOR and review['issued']==ISSUED
    v.checked(Path(pre.__file__),review['reviewer'])
    previous = json.loads(v.checked(root/'scores/summary.json',PRIOR).read_text())
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issuer = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    assert scores['study']==issuer['study']==998 and scores['issued']==issue_pin
    assert scores['previous']==PRIOR and issuer['parent']==ISSUED
    assert scores['outcomes']==v.PINS['nci_unmeasured_scored']
    assert issuer['history']==earlier.audit.audit.ARCHIVE and issuer['plan']==scores['plan']
    v.checked(Path('scripts/systems_growth_copula.py'),issuer['code'])
    v.checked(Path('scripts/systems_growth_copula_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_copula_plan.md'),issuer['plan'])
    scores_by_site = []
    for site in ('FF','FG'):
        file = site+'_date.npz'
        with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
            scores_by_site.append(z['mae'])
    shared = v.common_points(*scores_by_site,*(min(x[:86227]) for x in scores_by_site))
    print('Joint point improvements',len(shared),flush=True)
    record = dict(study=998,issued=issue_pin,scores=score_pin,panels={},forecasts={},
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    outputs = {k:v.checked(OUT/'issued'/k,h) for k,h in issuer['files'].items()}
    packets = []
    pin = ISSUED
    for folder in [root/'issued',pre.pre.OUT/'issued',pre.pre.pre.OUT/'issued',parent.OUT/'issued',earlier.OUT/'linked/issued',earlier.OUT/'issued',earlier.audit.OUT/'issued']:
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
        labels,p = earlier.audit.estimates(site,rows,older,packets[6])
        for files in reversed(packets[:6]):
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
    terms = ['matched','midpoint992',*NAMES[:-1]]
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
