"""906. Audit donor error transfer, all historical and current rivals, and every draw."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts import systems_growth_susceptibility_verify as previous_audit

surface = previous_audit.surface

context = surface.context

v = context.v
OUT = v.ROOT/'analyses/2026-12-19-systems-growth-heterogeneity'
PARENT = 'e52c18cdc1b25edc14ed52d617f1c49ad9651ae112f9f370792548097bbeb252'
SCORE = '1f4949df170d6831ceadec874a6c5c25e6be5d30cf5424db3c17807a4376a949'
KEYS = ['all','previous','all282','singles','controls','pre_susceptibility']


def groups(members):
    def prior(last):
        return np.array([i for i,m in enumerate(members) if max(m)<last or m==(last,)])
    return [np.arange(len(members)-1),prior(281),np.array([i for i,m in enumerate(members) if max(m)<282]),np.arange(290),
            np.array([i for i,m in enumerate(members) if min(m)>=282 and max(m)<290]),prior(272)]


def folds(train,test):
    """Union plates sharing any unordered pair. Root is the earliest sorted plate."""
    plates = sorted(set(zip(train.experiment,train.plate)))
    index = {plate:j for j,plate in enumerate(plates)}
    parent = list(range(len(plates)))
    owner = {}
    def root(a):
        while parent[a]!=a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for exp,plate,pair in zip(train.experiment,train.plate,train.pair):
        j = index[exp,plate]
        i,k = root(j),root(owner.setdefault(pair,j))
        parent[max(i,k)] = min(i,k)
    label = np.array([root(owner[p]) for p in train.pair])
    size = np.bincount(label)
    mass,assigned = [0]*4,{}
    for k in sorted(set(label),key=lambda j:(-size[j],j)):
        bucket = mass.index(min(mass))
        mass[bucket] += size[k]
        assigned[k] = bucket
    return np.r_[[assigned[j] for j in label],
                 [assigned[root(owner[p])] if p in owner else -1 for p in test.pair]]


def profile(donor,query,start):
    """Compute each weighted CDF and inverse by sorting the source residuals."""
    def shape(x):
        return np.column_stack([x[:,1],np.maximum(abs(x[:,1]-x[:,0]),3),
                                np.maximum(abs(x[:,1]-x[:,2]),3)])
    one = query.ndim==1
    d,r = shape(donor),shape(np.atleast_2d(query))
    err = donor[:,3]-d[:,0]
    z = err/np.where(err<0,d[:,1],d[:,2])
    w = 1/(1+np.sum(((d-r[:,None,:])/[20,8,8])**2,axis=2))
    t = r[:,0]-np.asarray(start)
    fields = []
    for mode,delta in enumerate((z,err,np.r_[z[-1],z[:-1]],z)):
        order = np.argsort(delta)
        h = w[:,order] if mode!=3 else np.ones_like(w)
        cum = np.cumsum(h,axis=1)
        cum /= cum[:,[-1]]
        adjustment = delta[order]
        if mode!=1:
            adjustment = np.where(adjustment<0,r[:,[1]],r[:,[2]])*adjustment
        a = t[:,None]+adjustment
        ix = np.arange(len(t))
        quantiles = [a[ix,(cum>=p-1.e-13).argmax(1)] for p in [.10,.25,.5,.75,.9]]
        cdf = [np.where(a<=p,cum,0.).max(1) for p in [-10,-2,0,2,10]]
        fields.append(np.column_stack([t,r[:,1:],*quantiles,*cdf,h.sum(1)**2/(h*h).sum(1),
                                       np.full(len(t),len(donor))]))
    return np.stack(fields)[:,0] if one else np.stack(fields)


def audit_features(history,query,features,start,fits,fold):
    np.testing.assert_array_equal(fold,folds(history,query))
    assert fits.shape==(len(fold),3) and np.isfinite(fits).all()
    assert (np.diff(fits,axis=1)>=0).all() and (fits[fold<0]==0.).all()
    for col in (['experiment','plate'],['pair']):
        assert history.assign(split=fold[:len(history)]).groupby(col).split.nunique().max()==1
    def keys(table):
        flip = table['first'].astype(str)>table['second'].astype(str)
        x,y = table.dose_a.to_numpy(),table.dose_b.to_numpy()
        return pd.DataFrame(dict(pair=table.pair.to_numpy(),line=table.line.to_numpy(),
                                 a=np.where(flip,y,x),b=np.where(flip,x,y)))
    coded = keys(history)
    coded[['lo','mid','hi']] = fits[:len(history)]
    coded['y'] = history.response.to_numpy()
    cols = ['pair','a','b']
    pooled = coded.groupby(cols+['line'],sort=True).median().reset_index()
    index = pooled.groupby(cols).indices
    donor = pooled[['lo','mid','hi','y']].to_numpy()
    expected = np.zeros_like(features)
    for k,j in keys(query).groupby(cols).indices.items():
        i = index.get(k,[])
        if len(i)>=3:
            expected[:,j] = profile(donor[i],fits[len(history)+j],start[j])
    return v.near(expected,features)


def support(site,files,pred):
    frame = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl'))
    assert frame.loc[frame.newplate,'response'].isna().all()
    gap = 0.
    counts = {}
    for phase in ('development','held'):
        source = frame.loc[~frame.newplate]
        if phase=='development':
            labels = source.experiment+'/'+source.plate
            target = labels.map({label:int.from_bytes(hashlib.sha256(
                ('nci-archive-design-'+label).encode()).digest()[:8],'big')%6==0 for label in labels.unique()})
            history = source[~target]
            excluded = set(zip(history.line,history.pair))
            query = source[target & ~np.array([k in excluded for k in zip(source.line,source.pair)])]
        else:
            history,query = source,frame[frame.newplate]
        for keys in [('experiment','plate'),('line','pair')]:
            assert set(history[list(keys)].itertuples(index=False,name=None)).isdisjoint(
                query[list(keys)].itertuples(index=False,name=None))
        wells = ['center']+['r'+str(i) for i in range(8)]
        assert set(history[wells].to_numpy().ravel()).isdisjoint(query[wells].to_numpy().ravel())
        with np.load(files[site+'_'+phase+'.npz']) as z:
            np.testing.assert_array_equal(z['support'],history.center)
            np.testing.assert_array_equal(z['ids'],query.center)
            gap = max(gap,audit_features(history,query,z['features'],z['start'],z['fits'],z['fold']))
            if phase=='held':
                gap = max(gap,v.near(pred[:,281]+(pred[:,282]-pred[:,283])/2,pred[:,-1]))
                missing = z['features'][0,:,-1]<3
                np.testing.assert_array_equal(pred[missing,281],pred[missing,-1])
        counts[phase] = [len(history),len(query)]
    return dict(gap=gap,counts=counts)


def replay(key,r,y,p,labels,scores,previous,shared):
    report = scores['panels'][key]
    with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
        saved = dict(f)
    names,members = v.field(labels)
    roster = groups(members)
    assert len(names)==42196 and names==saved['names'].tolist()
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,deleted = v.deletions(r,third)
    nd = len(tags)
    assert tags==saved['omissions'].tolist()
    w = np.empty((nd+2048,len(y)))
    w[:nd] = deleted
    del deleted
    count = nd
    for b in v.sampling(r,third,2048):
        w[count:count+len(b)] = b
        count += len(b)
    w = w[:count]
    points,best = context.prior.reselect(r.pair,y,p,w,members,roster,saved['winners'])
    point_gap = v.near(points,saved['mae'])
    old_file = previous_audit.OUT/'scores'/(key+'.npz')
    with np.load(v.checked(old_file,previous['files'][key+'.npz'])) as f:
        old_points = pd.Series(points,index=names).iloc[roster[1]]
        assert len(f['mae'])==len(old_points)==39622
        prior_gap = v.near(f['mae'],old_points.loc[f['names']])
    fixed = saved['winners'][0,[1,0]].tolist()+[names.index('nci'),244,281]+list(range(282,290))
    keys = KEYS+['previous_winner','expanded_winner','nci','recovery','susceptibility897']+labels[282:290]
    assert keys==list(report['groups'])==saved['groups'].tolist()
    def errors(ids):
        return np.column_stack([abs(y-p[:,members[i]].mean(1)) for i in ids])
    error = errors(fixed+[-1])
    short = w@error
    joint = np.column_stack([best,short[:,:-1]-short[:,[-1]]])
    gap = v.near(joint,saved['gains'])
    extra = {}
    for a in range(0,len(shared),100):
        options = shared[a:a+100]
        vs_prior = best[:,[1]]-w@(errors(options)-error[:,[-1]])
        extra.update({names[i]:dict(mae=points[i],**v.descriptive(vs_prior[:,j],nd))
                      for j,i in enumerate(options)})
    del w
    long = np.vstack([b@error for b in v.sampling(r,third,32768)])
    contrast = long[:,:-1]-long[:,[-1]]
    fixed_gap = v.near(contrast,saved['fixed_draws'])
    assert report['draws']==count-nd and report['fixed_draws']==len(long)
    assert report['wells']==len(r) and report['pairs']==r.pair.nunique()
    assert report['rank']==1+int((saved['mae'][:-1]<saved['mae'][-1]).sum())
    v.near(report['mae'],points[-1])
    for j,(k,i) in enumerate(zip(keys,[*saved['winners'][0],*fixed],strict=True)):
        info = report['groups'][k]
        assert info['winner']==names[i]
        v.near([info['mae'],info['gain'],info['pct'],info['worst_deletion']],
               [points[i],joint[0,j],100*joint[0,j]/points[i],joint[1:nd,j].min()])
        assert info['negative']==int((saved['gains'][1:nd,j]<=0).sum())
        v.limits(info['ci'],joint[nd:,j])
        if j>=len(roster):
            v.limits(info['fixed_ci'],contrast[:,j-len(roster)])
    print('Replayed',key,flush=True)
    return dict(point_gap=point_gap,prior_gap=prior_gap,contrast_gap=gap,fixed_gap=fixed_gap,
                draws=count-nd,fixed_draws=len(long),omissions=nd-1,secondary=extra)


def main(issue_pin,score_pin):
    if not __debug__:
        raise ValueError('Assertions required')
    v.checked(Path(context.prior.__file__),'156f5e0d29f7be660147529719c992364c4375d60abcdefb29749db317233b5b')
    v.checked(Path(v.__file__),'4d83c1a75611bb816071d067abef61a09903a27130f53e6d79c8571690f50e04')
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issued = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    previous = json.loads(v.checked(previous_audit.OUT/'scores/summary.json',SCORE).read_text())
    parent = json.loads(v.checked(previous_audit.OUT/'issued/issued.json',PARENT).read_text())
    latent = json.loads(v.checked(surface.OUT/'issued/issued.json',previous_audit.PARENT).read_text())
    controls = json.loads(v.checked(context.OUT/'issued/issued.json',surface.PARENT).read_text())
    transport = json.loads(v.checked(context.prior.ROOT/'issued/issued.json',context.PARENT).read_text())
    recovery = json.loads(v.checked(v.OUT/'issued/issued.json',context.prior.ISSUED).read_text())
    assert issued['study']==scores['study']==906 and scores['issued']==issue_pin
    assert issued['parent']==PARENT and scores['previous']==SCORE and previous['issued']==PARENT
    assert parent['parent']==previous_audit.PARENT and latent['parent']==surface.PARENT and controls['parent']==context.PARENT and scores['outcomes']==v.PINS['nci_unmeasured_scored']
    v.checked(Path('scripts/systems_growth_heterogeneity.py'),issued['code'])
    v.checked(Path('scripts/systems_growth_heterogeneity_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_heterogeneity_plan.md'),issued['plan'])
    verified = {k:v.checked(OUT/'issued'/k,h) for k,h in issued['files'].items()}
    point,limit = [],[]
    for s in ('FF','FG'):
        key = s+'_date'
        with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
            point.append(f['mae'])
            names = f['names'].tolist()
        limit.append(scores['panels'][key]['groups']['previous']['mae'])
    shared = v.common_points(*point,*limit)
    print('Joint point improvements',len(shared),flush=True)
    results,validation = {},{}
    for site,n in [('FG',3960),('FF',11187)]:
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        files = [v.original('nci_vote_historical',site+'_issued.npz')]
        for root,ledger in [(v.OUT,recovery),(context.prior.ROOT,transport),(context.OUT,controls),(surface.OUT,latent),(previous_audit.OUT,parent)]:
            files.append(v.checked(root/'issued'/(site+'.npz'),ledger['files'][site+'.npz']))
        labels,parts = [],[]
        for file in files+[verified[site+'.npz']]:
            with np.load(file) as z:
                np.testing.assert_array_equal(z['ids'],rows.center)
                parts.append(z['values'])
                labels.extend(z['names'].tolist())
        p = np.column_stack(parts)
        assert p.shape==(n,291) and labels[-1]=='heterogeneity906'
        validation[site] = support(site,verified,p)
        single = rows.pair.isin([k for k,g in rows.groupby('pair') if len(set(g.line))==1]).to_numpy()
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            y = z['values']
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            keep = {'single':single,'multiple':~single}.get(view,np.ones(n,bool))
            results[key] = replay(key,rows[keep],y[keep],p[keep],labels,scores,previous,shared)
    passed = {k:all(g['ci']['0.975'][0]>0 and g['negative']==0
                    for g in (scores['panels'][s+'_date']['groups'][k] for s in ('FG','FF')))
              for k in ('all','susceptibility897','raw906','rotated906','median906','uniform906')}
    passed['attribution'] = all(passed[k] for k in ('susceptibility897','raw906','rotated906'))
    assert passed==scores['passed']
    record = dict(study=906,issued=issue_pin,scores=score_pin,passed=passed,panels=results,
                  shared=[names[i] for i in shared],support=validation,
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (OUT/'verification.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main(*sys.argv[1:])
