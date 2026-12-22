"""933. Independent matching, float64 attention and exhaustive comparison replay."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from scripts import systems_growth_factors_verify as parent_audit
from scripts.systems_growth_heterogeneity_verify import previous_audit, surface, context, v

prior = parent_audit.prior
OUT = v.ROOT/'analyses/2026-12-19-systems-growth-contextual'
PARENT = 'de5e9973016fe20b9d11d7bc6c18c29c8ee9adf6541ac6a687f43e10a2a5dc5a'
SCORE = 'e4b45193b6d2bf788c5e060f5e7bc1870055869692d09468b4f0dc94bf9cbfed'
FEATURE = '7ba4c62bd2ef9cce481d04be2051872325e17670f7ec373d8a6e1061fdaba5d5'
KEYS = ['all','previous','all300','singles','controls','pre_factors']


def groups(members):
    def previous(last):
        return np.array([i for i,m in enumerate(members) if max(m)<last or m==(last,)])
    return [np.arange(len(members)-1),previous(299),np.array([i for i,m in enumerate(members) if max(m)<300]),
            np.arange(308),np.array([i for i,m in enumerate(members) if min(m)>=300 and max(m)<308]),previous(290)]


def verify_table(training,receiving,fits,start,extra,table,n):
    frame = pd.concat([training,receiving],ignore_index=True)
    split = len(training)
    features = frame[[k+str(j) for k in 'ab' for j in range(3)]].to_numpy().reshape(len(frame),2,3)
    doses = frame[['dose_a','dose_b']].to_numpy()
    swap = (frame['first'].astype(str)>frame.second.astype(str)).to_numpy()
    features[swap] = features[swap,::-1]
    doses[swap] = doses[swap,::-1]
    keys = pd.DataFrame(dict(pair=frame.pair,a=doses[:,0],b=doses[:,1],line=frame.line))
    lo,mid,hi = fits.T
    z = np.column_stack([features.reshape(len(frame),6),mid,mid-lo,hi-mid])
    errors = training.response.to_numpy()-mid[:split]
    donor = pd.DataFrame(np.column_stack([z[:split],errors])).groupby(
        [keys[k].to_numpy()[:split] for k in keys],sort=True).median()
    lookup = donor.groupby(level=[0,1,2]).indices
    for key,ids in keys.iloc[split:].groupby(['pair','a','b']).indices.items():
        matched = donor.to_numpy()[lookup.get(key,[])]
        size = len(matched)
        assert np.all(n[ids]==size)
        if size<3:
            assert not table[ids].any() and not extra[ids].any()
            continue
        r = z[ids+split]
        q = r[:,6:].copy()
        q[:,0] -= start[ids]
        v.near(extra[ids],np.arcsinh(q/10))
        mono = [abs(np.arcsinh((r[:,None,j:j+3]-100)/30)
                    -np.arcsinh((matched[:,j:j+3]-100)/30)) for j in (0,3)]
        gap = np.arcsinh((r[:,None,6:9]-matched[:,6:9])/10)
        e = matched[:,9]/10
        signed = np.column_stack([np.arcsinh(e),np.minimum(np.maximum(e,-5),5),np.arcsinh(abs(e))])
        expected = np.concatenate([mono[0]+mono[1],abs(mono[0]-mono[1]),gap,abs(gap),
                                   np.broadcast_to(signed,gap.shape)],axis=2)
        np.testing.assert_array_equal(table[ids,:size],expected.astype(np.float32))
        assert not table[ids,size:].any()
    return dict(queries=len(n),supported=int((n>=3).sum()),median_lines=float(np.median(n[n>=3])))


def calculate(x,z,n,weights,plain,controls):
    """Use float64 and a different contraction for all 18 network snapshots."""
    x,z = x.astype(float),z.astype(float)
    def layer(t,name,last=False):
        a = t@weights[name+'.weight'].astype(float).T+weights[name+'.bias']
        return a if last else a*expit(a)
    def forecast(q):
        for j in (0,2,4,6):
            q = layer(q,'predict.'+str(j),last=j==6)
        return q[:,0]
    def exposed(block):
        logits = np.zeros((*block.shape[:2],3)) if plain else layer(
            layer(block,'score.0'),'score.2',last=True)
        logits[np.arange(block.shape[1])>=np.maximum(1,n[:,None])] = -np.inf
        alpha = softmax(logits,axis=1)
        means = np.einsum('ijk,ijl->ikl',alpha,block).reshape(len(x),45)
        q = np.column_stack([x,np.log1p(n),means])
        q[n<3,88:] = 0.
        return forecast(q),1/np.square(alpha).sum(1)
    full,effective = exposed(z)
    predictions = [full,forecast(np.column_stack([x[:,:88],np.zeros((len(x),49))]))]
    if controls:
        shifted = z.copy()
        idx = (np.arange(z.shape[1])-1)%np.maximum(1,n[:,None])
        shifted[:,:,12:] = np.take_along_axis(z[:,:,12:],idx[:,:,None],axis=1)
        predictions.append(exposed(shifted)[0])
        z[:,:,:6] = 0.
        predictions.append(exposed(z)[0])
    return np.column_stack(predictions),effective


def network(held,files,site,pred,labels,normalization):
    with np.load(files[site+'_held.npz']) as subset:
        x,z,n = subset['x'],subset['table'],subset['count']
        start = subset['offset']
        middle,scale = normalization
        inputs = np.column_stack([np.arcsinh((x-middle)/scale),subset['extra']]).astype(np.float32)
    branches = []
    attention = []
    for mode in ('full','uniform','dense'):
        estimates = []
        for seed in [9330,9331]:
            for step in (1200,1350,1500):
                with np.load(files[f'{mode}_{seed}_{step}.npz']) as a:
                    weights = dict(a)
                values,effective = [],[]
                for k in range(0,len(x),256):
                    i = slice(k,k+256)
                    y,sizes = calculate(inputs[i],z[i],n[i],weights,mode=='uniform',mode=='full')
                    values.append(y)
                    effective.append(sizes)
                estimates.append(np.vstack(values))
                if mode=='full':
                    attention.append(np.vstack(effective))
        branches.append(start[:,None]+10.*np.mean(estimates,axis=0))
    full,uniform,dense = branches
    actual = np.column_stack([full[:,:2],uniform,dense,full[:,2:]])
    with np.load(files[site+'.npz']) as a:
        difference = abs(actual-a['components'])
        assert difference.max()<.0001
    anchor = pred[:,[labels.index('no_noise897'),labels.index('raw906')]].mean(1)
    indices = [(2,3),(4,5),(6,1),(7,1),(0,1)]
    direct = np.column_stack([actual[:,[0,1,2,4]],*[anchor+(actual[:,i]-actual[:,j])/2 for i,j in indices]])
    assert np.abs(pred[:,300:]-direct).max()<.0001
    np.testing.assert_array_equal(pred[n<3,-1],anchor[n<3])
    held.update(component_gap=float(difference.max()),forecast_gap=float(abs(pred[:,300:]-direct).max()),
                median_effective=float(np.median(np.stack(attention)[:,n>=3])),
                median_absolute_correction=float(np.median(abs(pred[n>=3,-1]-anchor[n>=3]))))


def base_features(site,phase):
    name = site+'_'+phase
    root = v.OLD/('nci_replicates_historical_'+FEATURE[:12])/'data'
    entries = v.checked(root/'historical.sha256',FEATURE).read_text().splitlines()
    def read(file):
        key = '2026-12-17-nci-replicates/'+file
        pins = [r[:64] for r in entries if r[66:]==key]
        assert len(pins)==1
        return v.checked(root/key,pins[0])
    with np.load(read(name+'.npz')) as z:
        return np.column_stack([np.load(read(name+'_base0.npy')),z['starts'].T,
                                np.sort(z['middle'],axis=1)[:,::-1]])


def support(site,files,pred,labels,hist,normalization):
    frame = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl'))
    assert frame.loc[frame.newplate,'response'].isna().all()
    counts = {}
    for phase in ('development','held'):
        source = frame.loc[~frame.newplate]
        if phase=='development':
            labels_plate = source.experiment+'/'+source.plate
            target = labels_plate.map({label:int.from_bytes(hashlib.sha256(
                ('nci-archive-design-'+label).encode()).digest()[:8],'big')%6==0 for label in labels_plate.unique()})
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
        key = site+'_'+phase+'.npz'
        with np.load(files[key]) as z, np.load(v.checked(prior.OUT/'issued'/key,hist['files'][key])) as earlier:
            np.testing.assert_array_equal(z['support'],history.center)
            np.testing.assert_array_equal(z['ids'],query.center)
            np.testing.assert_array_equal(earlier['fold'],prior.folds(history,query))
            np.testing.assert_array_equal(earlier['start'],z['x'][:,84])
            np.testing.assert_array_equal(base_features(site,phase),z['x'])
            weights = .5/query.pair.nunique()/query.groupby('pair').pair.transform('size').to_numpy()
            v.near(weights,z['weight'])
            offset = ((query.response.to_numpy()-earlier['start'])/10 if phase=='development'
                      else earlier['start'])
            v.near(z['offset'],offset)
            counts[phase] = verify_table(history,query,earlier['fits'],earlier['start'],
                                         z['extra'],z['table'],z['count'])
            print('Checked donor table',site,phase,flush=True)
    network(counts['held'],files,site,pred,labels,normalization)
    print('Replayed all snapshots',site,flush=True)
    return counts


def replay(key,r,y,p,labels,scores,previous,shared):
    report = scores['panels'][key]
    with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
        saved = dict(f)
    names,members = v.field(labels)
    roster = groups(members)
    assert len(names)==47587 and names==saved['names'].tolist()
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
    old_file = parent_audit.OUT/'scores'/(key+'.npz')
    with np.load(v.checked(old_file,previous['files'][key+'.npz'])) as f:
        old_points = pd.Series(points,index=names).iloc[roster[1]]
        assert len(f['mae'])==len(old_points)==44851
        prior_gap = v.near(f['mae'],old_points.loc[f['names']])
    fixed = saved['winners'][0,[1,0]].tolist()+[names.index(k) for k in
        ('no_noise897+raw906','nci','recovery','susceptibility897','raw906','heterogeneity906','factors921')]+list(range(300,308))
    keys = KEYS+['previous_winner','expanded_winner','anchor','nci','recovery','susceptibility897',
                 'raw906','heterogeneity906','factors921']+labels[300:308]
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
    previous = json.loads(v.checked(parent_audit.OUT/'scores/summary.json',SCORE).read_text())
    parent = json.loads(v.checked(parent_audit.OUT/'issued/issued.json',PARENT).read_text())
    hist = json.loads(v.checked(prior.OUT/'issued/issued.json',parent_audit.PARENT).read_text())
    start897 = json.loads(v.checked(previous_audit.OUT/'issued/issued.json',prior.PARENT).read_text())
    latent = json.loads(v.checked(surface.OUT/'issued/issued.json',previous_audit.PARENT).read_text())
    controls = json.loads(v.checked(context.OUT/'issued/issued.json',surface.PARENT).read_text())
    transport = json.loads(v.checked(context.prior.ROOT/'issued/issued.json',context.PARENT).read_text())
    recovery = json.loads(v.checked(v.OUT/'issued/issued.json',context.prior.ISSUED).read_text())
    assert issued['study']==scores['study']==933 and scores['issued']==issue_pin
    assert issued['parent']==PARENT and scores['previous']==SCORE and previous['issued']==PARENT
    assert parent['parent']==parent_audit.PARENT and hist['parent']==prior.PARENT and start897['parent']==previous_audit.PARENT and latent['parent']==surface.PARENT and controls['parent']==context.PARENT and scores['outcomes']==v.PINS['nci_unmeasured_scored']
    v.checked(Path('scripts/systems_growth_contextual.py'),issued['code'])
    v.checked(Path('scripts/systems_growth_contextual_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_contextual_plan.md'),issued['plan'])
    verified = {k:v.checked(OUT/'issued'/k,h) for k,h in issued['files'].items()}
    x = np.vstack([base_features(k,'development') for k in ('FF','FG')])
    lo,mid,hi = np.percentile(x,[25,50,75],axis=0)
    normalization = (mid,np.maximum(1.,hi-lo))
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
        for root,ledger in [(v.OUT,recovery),(context.prior.ROOT,transport),(context.OUT,controls),(surface.OUT,latent),(previous_audit.OUT,start897),(prior.OUT,hist),(parent_audit.OUT,parent)]:
            files.append(v.checked(root/'issued'/(site+'.npz'),ledger['files'][site+'.npz']))
        labels,parts = [],[]
        for file in files+[verified[site+'.npz']]:
            with np.load(file) as z:
                np.testing.assert_array_equal(z['ids'],rows.center)
                parts.append(z['values'])
                labels.extend(z['names'].tolist())
        p = np.column_stack(parts)
        assert p.shape==(n,309) and labels[-1]=='contextual933'
        validation[site] = support(site,verified,p,labels,hist,normalization)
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
              for k in ('all','anchor','uniform933','displaced933','unthinned933','no_curve933')}
    passed['attribution'] = all(passed[k] for k in ('anchor','uniform933','displaced933'))
    assert passed==scores['passed']
    record = dict(study=933,issued=issue_pin,scores=score_pin,passed=passed,panels=results,
                  shared=[names[i] for i in shared],support=validation,
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (OUT/'verification.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main(*sys.argv[1:])
