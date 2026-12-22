"""897. Audit conditional regression, all historical and current rivals, and every draw."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts import systems_growth_surface_verify as surface

context = surface.context

v = context.v
OUT = v.ROOT/'analyses/2026-12-19-systems-growth-susceptibility'
PARENT = 'a78a3d85d90c6fa19f7954cd92146a1411eed5dab0c9c7ff2d40a9cb8d0058a3'
SCORE = '51482e63a276d60ba37a71a2a47b0e8409786a084e5889177e24c9b13f5a1183'
KEYS = ['all','previous','all273','singles','controls','pre_surface']


def groups(members):
    def prior(last):
        return np.array([i for i,m in enumerate(members) if max(m)<last or m==(last,)])
    return [np.arange(len(members)-1),prior(272),np.array([i for i,m in enumerate(members) if max(m)<273]),np.arange(281),
            np.array([i for i,m in enumerate(members) if min(m)>=273 and max(m)<281]),prior(263)]


def profile(x,y,q,start,mode):
    """Alternative local calculation by eliminating the intercept analytically."""
    def offsets(rows):
        low,high = np.sort(rows[:,[1,4]],axis=1).T
        return np.column_stack([np.zeros(len(rows)),np.where(low<0,low,
                                np.minimum(low,100)*np.minimum(high,100)*.01),low])
    single = q.ndim==1
    queries = np.atleast_2d(q)
    median = np.median(x,axis=0)
    mad = np.median(abs(x-median),axis=0)
    clean = np.clip((np.vstack([x,queries])-median)/np.maximum(mad*1.4826,10),-4,4)
    z,t = clean[:len(x)],clean[len(x):]
    dist = np.linalg.norm(z-t[:,None,:],axis=2)
    w = np.ones_like(dist) if mode==2 else 6./(6.+dist**2)
    s = w.sum(1)
    weights = w/s[:,None]
    r = y[:,None]-offsets(x)
    location = np.median(r,axis=0)
    r = np.clip(r,location-60.,location+60.)
    if mode==1:
        r = np.vstack([r[-1],r[:-1]])
    means = weights@z
    centered = z-means[:,None,:]
    test = t-means
    gram = centered.transpose(0,2,1)@(w[:,:,None]*centered)+8*np.eye(6)
    rbar = weights@r
    rhs = np.concatenate([centered,test[:,None,:]],axis=1).transpose(0,2,1)
    projection = np.linalg.solve(gram,rhs).transpose(0,2,1)
    v = (projection[:,:-1]*centered).sum(2)
    influence = weights+v*w
    h = 1/s+(projection[:,-1]*test).sum(1)
    fitted = (projection@(centered.transpose(0,2,1)@(w[:,:,None]*r)))
    def scale(error,hat):
        return np.linalg.norm(error/(1.-hat[:,:,None]),axis=1)/np.sqrt(len(x))
    flat = scale(r-rbar[:,None,:],weights)
    sigma = scale(r-rbar[:,None,:]-fitted[:,:-1],influence)
    recovered = np.column_stack([rbar+offsets(queries)-np.asarray(start).reshape(-1,1),
                fitted[:,-1],flat,sigma,sigma*np.sqrt(1+h[:,None]),s**2/(w**2).sum(1),
                h,dist.min(1),np.repeat(len(y),len(t)),np.linalg.norm(dist,axis=1)/np.sqrt(len(y))])
    return recovered[0] if single else recovered


def audit_features(history,query,features,start):
    columns = ['a0','a1','a2','b0','b1','b2']
    def ordered(frame):
        x = frame[columns+['dose_a','dose_b']].to_numpy(dtype=float)
        flip = frame['first'].astype(str)>frame['second'].astype(str)
        x[flip] = x[flip][:,[3,4,5,0,1,2,7,6]]
        return pd.DataFrame(x,columns=columns+['d1','d2']).assign(pair=frame.pair.to_numpy(),
                           line=frame.line.to_numpy())
    keys = ['pair','d1','d2']
    donors = ordered(history).assign(growth=history.response.to_numpy())
    table = donors.groupby(keys+['line'],sort=True).median().reset_index()
    index = table.groupby(keys).indices
    recv = ordered(query)
    values = table[columns+['growth']].to_numpy()
    singles = recv[columns].to_numpy()
    expected = np.zeros_like(features)
    for key,ids in recv.groupby(keys).indices.items():
        donors = index.get(key,[])
        if len(donors)>=3:
            matched = values[donors]
            for j in range(3):
                expected[j,ids] = profile(matched[:,:6],matched[:,-1],singles[ids],start[ids],j)
    return v.near(features,expected)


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
            gap = max(gap,audit_features(history,query,z['features'],z['start']))
            if phase=='held':
                gap = max(gap,v.near(pred[:,244]+(pred[:,273]-pred[:,274])/2,pred[:,-1]))
                missing = z['features'][0,:,18]<3
                np.testing.assert_array_equal(pred[missing,244],pred[missing,-1])
        counts[phase] = [len(history),len(query)]
    return dict(gap=gap,counts=counts)


def replay(key,r,y,p,labels,scores,previous,shared):
    report = scores['panels'][key]
    with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
        saved = dict(f)
    names,members = v.field(labels)
    roster = groups(members)
    assert len(names)==39622 and names==saved['names'].tolist()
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
    old_file = surface.OUT/'scores'/(key+'.npz')
    with np.load(v.checked(old_file,previous['files'][key+'.npz'])) as f:
        old_points = pd.Series(points,index=names).iloc[roster[1]]
        assert len(f['mae'])==len(old_points)==37129
        prior_gap = v.near(f['mae'],old_points.loc[f['names']])
    fixed = saved['winners'][0,[1,0]].tolist()+[names.index('nci'),244,272]+list(range(273,281))
    keys = KEYS+['previous_winner','expanded_winner','nci','recovery','surface891']+labels[273:281]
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
    previous = json.loads(v.checked(surface.OUT/'scores/summary.json',SCORE).read_text())
    parent = json.loads(v.checked(surface.OUT/'issued/issued.json',PARENT).read_text())
    controls = json.loads(v.checked(context.OUT/'issued/issued.json',surface.PARENT).read_text())
    transport = json.loads(v.checked(context.prior.ROOT/'issued/issued.json',context.PARENT).read_text())
    recovery = json.loads(v.checked(v.OUT/'issued/issued.json',context.prior.ISSUED).read_text())
    assert issued['study']==scores['study']==897 and scores['issued']==issue_pin
    assert issued['parent']==PARENT and scores['previous']==SCORE and previous['issued']==PARENT
    assert parent['parent']==surface.PARENT and controls['parent']==context.PARENT and scores['outcomes']==v.PINS['nci_unmeasured_scored']
    v.checked(Path('scripts/systems_growth_susceptibility.py'),issued['code'])
    v.checked(Path('scripts/systems_growth_susceptibility_score.py'),scores['code'])
    v.checked(Path('docs/repeat_systems_growth_susceptibility_plan.md'),issued['plan'])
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
        for root,ledger in [(v.OUT,recovery),(context.prior.ROOT,transport),(context.OUT,controls),(surface.OUT,parent)]:
            files.append(v.checked(root/'issued'/(site+'.npz'),ledger['files'][site+'.npz']))
        labels,parts = [],[]
        for file in files+[verified[site+'.npz']]:
            with np.load(file) as z:
                np.testing.assert_array_equal(z['ids'],rows.center)
                parts.append(z['values'])
                labels.extend(z['names'].tolist())
        p = np.column_stack(parts)
        assert p.shape==(n,282) and labels[-1]=='susceptibility897'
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
              for k in ('all','recovery','location897','rotated897','no_noise897','uniform897')}
    passed['attribution'] = all(passed[k] for k in ('recovery','location897','rotated897'))
    assert passed==scores['passed']
    record = dict(study=897,issued=issue_pin,scores=score_pin,passed=passed,panels=results,
                  shared=[names[i] for i in shared],support=validation,
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (OUT/'verification.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main(*sys.argv[1:])
