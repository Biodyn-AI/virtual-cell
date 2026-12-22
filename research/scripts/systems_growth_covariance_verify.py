"""956. Independently solve joint covariance, calibrated shift and full comparison."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from scripts import systems_growth_geometry_verify as geometry
from scripts import systems_growth_interactions_verify as previous_check
from scripts.systems_growth_heterogeneity_verify import previous_audit, surface, context, v

calendar_check = previous_check.previous_check
parent_audit = previous_check.parent_audit
prior = parent_audit.prior
factors = parent_audit.parent_audit
OUT = v.ROOT/'analyses/2026-12-19-systems-growth-covariance'
PARENT = '7f39ee23ff12348b255ce12259ea7b9d8426c430895e8584c341040712fba5d4'
SCORE = '2ec8fa67ce103884dd8d2a3b59832177663294d7e38d8b2dbe12543aaef985f2'
KEYS = ['all','previous']+['951_'+k for k in geometry.KEYS]+['singles','controls','matched','new_matched']
GRID = geometry.GRID
ARCHIVE = geometry.ARCHIVE
historical = geometry.historical


def field(labels):
    base_names,entries,earlier = geometry.field(labels[:664])
    direct = [*range(335),*[labels.index(x) for x in GRID]]
    entries.extend((j,) for j in range(664,672))
    for j in range(663,672):
        entries.extend((k,j) for k in direct+list(range(663,j)))
    entries.append((672,))
    names = ['+'.join(labels[i] for i in m) for m in entries]
    def include(eligible):
        return np.array([k for k,m in enumerate(entries) if eligible.issuperset(m)])
    seen = set(direct+list(range(663,672)))
    singles = np.array([j for j,m in enumerate(entries) if len(m)==1 and m[0] in seen])
    earlier_full = {labels.index(k) for k in ['visible951','summary951','uncoupled951',
                    'reversed951','tree951','geometry951']}
    new = {labels.index(k) for k in ['visible956','conditional956','independent956','reversed956','tree956']}
    return names,entries,[np.arange(len(names)-1),np.arange(len(base_names)),*earlier,
            singles,include(set(range(664,672))),include(earlier_full|new),include(new)]


def fit(history):
    """Estimate the same leading eigenspace with the partial-spectrum LAPACK driver."""
    from scipy.linalg import eigh
    n,m,d = history.shape
    obs = np.isfinite(history)
    active = obs.any(0)
    avg = np.zeros((m,d))
    avg[active] = np.nanmedian(history[:,active],axis=0)
    cnt = np.maximum(1,obs.sum(0))
    dev = np.nan_to_num(history-avg)
    scale = np.maximum(np.linalg.norm(dev,axis=0)/np.sqrt(cnt),5.)
    x = (dev/(scale*np.sqrt(cnt))).reshape(n,-1)
    lam,vect = eigh(x.T@x,subset_by_index=[max(0,m*d-16),m*d-1],driver='evr')
    factor = (vect*np.sqrt(np.maximum(lam,0.))).reshape(m,d,-1)
    block = x.reshape(n,m,d).transpose(1,2,0)
    noise = block@block.swapaxes(1,2)-factor@factor.swapaxes(1,2)+.2*np.eye(d)
    return avg,scale,factor,noise


def recover(fitted,obs,i,j,base,mode):
    """Whiten donor blocks and solve using QR of the augmented observation system."""
    avg,scale,factor,noise = fitted
    center = avg.shape[1]//2
    target = factor[j,center]
    if mode==2:
        movement = np.zeros(len(j))
        projected = target
    else:
        z = ((obs[:,[4]] if mode==0 else obs)-avg[i])/scale[i]
        if mode==3:
            z = z[:,::-1]
        keep = [center] if mode==1 else list(range(avg.shape[1]))
        blocks = noise[i][:,keep][:,:,keep]
        f = factor[i][:,keep]
        white = np.linalg.solve(np.linalg.cholesky(blocks),np.dstack([z[:,keep],f]))
        rank = target.shape[1]
        stacked = white.reshape(-1,rank+1)
        rhs = np.r_[stacked[:,0],np.zeros(rank)]
        q,r = np.linalg.qr(np.vstack([stacked[:,1:],np.eye(rank)]))
        projected = np.linalg.solve(r.T,target.T).T
        movement = projected@(q.T@rhs)
    unc = np.sqrt(np.sum(projected**2,axis=1)+noise[j,center,center])
    raw = np.median(obs,0)
    if mode==0:
        raw[:4],raw[5:] = 0.,0.
    mu,unit = avg[j,center],scale[j,center]
    delta = movement*unit
    return np.column_stack([base,mu,unit,delta,base+mu+delta,unc*unit,
                            np.full(len(j),np.log(1+len(i))),np.tile(raw,(len(j),1))])


def rebuild(history,query,grids,start,reference,counts,fold):
    n = len(history)
    frame = pd.concat([history,query],ignore_index=True)
    flipped = frame['first'].astype(str).to_numpy()>frame.second.astype(str).to_numpy()
    a,b = [frame[[drug+str(k) for k in range(3)]].to_numpy() for drug in 'ab']
    minimum = np.minimum(a[:,:,None],b[:,None,:])
    expected = np.where(minimum<0,minimum,np.minimum(100,a[:,:,None])*np.minimum(100,b[:,None,:])/100)
    errors = grids-expected[:n]
    errors[flipped[:n]] = errors[flipped[:n]].swapaxes(1,2)
    a,b = frame.dose_a.to_numpy(),frame.dose_b.to_numpy()
    first = frame['first'].astype(str)
    second = frame.second.astype(str)
    keys = pd.DataFrame(dict(left=np.where(flipped,second,first),right=np.where(flipped,first,second),
                         low=np.where(flipped,b,a),high=np.where(flipped,a,b)))
    slot,groups = pd.factorize(pd.MultiIndex.from_frame(keys))
    lines,idx = pd.factorize(frame.line,sort=True)
    collapsed = pd.DataFrame(errors.reshape(n,9)).groupby([slot[:n],lines[:n]]).median()
    pairs = np.full((len(groups),len(idx),9),np.nan)
    pairs[collapsed.index.get_level_values(0),collapsed.index.get_level_values(1)] = collapsed.to_numpy()
    features = np.zeros_like(reference)
    size = np.zeros(len(start))
    query_sets = pd.Series(slot[n:]).groupby(slot[n:]).indices
    for k in range(4):
        train = np.unique(slot[:n][fold[:n]!=k])
        assert not np.intersect1d(train,slot[fold==k]).size
        joint = fit(pairs[train])
        limited = fit(pairs[train,:,4:5])
        for pair in np.unique(slot[n:][fold[n:]==k]):
            j = query_sets[pair]
            i = np.flatnonzero(np.isfinite(pairs[pair,:,0]))
            assert not np.intersect1d(i,lines[j+n]).size
            size[j] = len(i)
            if len(i)>=3:
                for mode in range(5):
                    features[mode,j] = recover(limited if mode==0 else joint,pairs[pair,i],i,
                        lines[n+j],expected[n+j,1,1]-start[j],mode)
    np.testing.assert_array_equal(size,counts)
    error = v.near(reference,features)
    def gap(a,b):
        return float(np.median(abs(features[a,:,4]-features[b,:,4])))
    one = query.groupby('pair').line.transform('nunique').to_numpy()==1
    return dict(feature_gap=error,queries=len(query),support=n,sparse=int((size<3).sum()),
                median_donors=float(np.median(size)),median_conditioning=gap(4,1),
                median_reversal=gap(4,3),median_center_change=gap(4,0),
                single_conditioning=float(np.median(abs(features[4,one,4]-features[1,one,4]))) if one.any() else None)


def support(site,files,pred,labels,hist):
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
            np.testing.assert_array_equal(earlier['start'],z['start'])
            with np.load(historical(site,'history')) as f:
                columns = ['r'+str(i) for i in range(4)]+['center']+['r'+str(i) for i in range(4,8)]
                ids = f['ids']
                np.testing.assert_array_equal(ids.reshape(-1,9),source[columns])
                lookup = pd.Series(np.arange(len(source)),index=source.center)
                keep = lookup.loc[history.center].to_numpy()
                grids = f['growth'][keep]
                np.testing.assert_array_equal(grids[:,1,1],history.response)
            fold = prior.folds(history,query)
            np.testing.assert_array_equal(fold,z['fold'])
            counts[phase] = rebuild(history,query,grids,z['start'],z['features'],z['donors'],fold)
            print('Reconstructed grids',site,phase,flush=True)
    with np.load(files[site+'.npz']) as a:
        act = a['activation']
    assert act.shape==(5,2,len(pred))
    anchor = pred[:,[labels.index('no_noise897'),labels.index('raw906')]].mean(1)
    corrected = anchor[:,None]+(act[:,0]-act[:,1]).T/2.
    v.near(corrected,pred[:,[666,667,668,669,672]])
    v.near(act[-1].T,pred[:,664:666])
    counts['held']['median_correction'] = float(np.median(abs(pred[:,-1]-anchor)))
    return counts


def replay(key,r,y,p,labels,scores,previous,shared):
    report = scores['panels'][key]
    with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
        saved = dict(f)
    names,members,roster = field(labels)
    assert len(names)==61048 and names==saved['names'].tolist()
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
    old_file = geometry.OUT/'scores'/(key+'.npz')
    with np.load(v.checked(old_file,previous['files'][key+'.npz'])) as f:
        old_points = pd.Series(points,index=names).iloc[roster[1]]
        assert len(f['mae'])==len(old_points)==57952
        prior_gap = v.near(f['mae'],old_points.loc[f['names']])
    fixed = saved['winners'][0,[1,0,3]].tolist()+[names.index(k) for k in
        ('no_noise897+raw906','nci','recovery','susceptibility897','raw906','heterogeneity906','factors921','contextual933')]+[names.index(k) for k in labels[309:335]+GRID+labels[663:672]]
    keys = KEYS+['previous_winner','expanded_winner','previous946','anchor','nci','recovery','susceptibility897',
                 'raw906','heterogeneity906','factors921','contextual933']+labels[309:335]+GRID+labels[663:672]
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
    previous = json.loads(v.checked(geometry.OUT/'scores/summary.json',SCORE).read_text())
    before = json.loads(v.checked(geometry.OUT/'issued/issued.json',PARENT).read_text())
    assert before['parent']==geometry.PARENT
    interactions = json.loads(v.checked(previous_check.OUT/'issued/issued.json',geometry.PARENT).read_text())
    assert interactions['parent']==previous_check.PARENT and issued['history']==ARCHIVE
    calendar = json.loads(v.checked(calendar_check.OUT/'issued/issued.json',previous_check.PARENT).read_text())
    assert calendar['parent']==calendar_check.PARENT
    parent = json.loads(v.checked(parent_audit.OUT/'issued/issued.json',calendar['parent']).read_text())
    factor = json.loads(v.checked(factors.OUT/'issued/issued.json',parent_audit.PARENT).read_text())
    hist = json.loads(v.checked(prior.OUT/'issued/issued.json',factors.PARENT).read_text())
    start897 = json.loads(v.checked(previous_audit.OUT/'issued/issued.json',prior.PARENT).read_text())
    latent = json.loads(v.checked(surface.OUT/'issued/issued.json',previous_audit.PARENT).read_text())
    controls = json.loads(v.checked(context.OUT/'issued/issued.json',surface.PARENT).read_text())
    transport = json.loads(v.checked(context.prior.ROOT/'issued/issued.json',context.PARENT).read_text())
    recovery = json.loads(v.checked(v.OUT/'issued/issued.json',context.prior.ISSUED).read_text())
    assert issued['study']==scores['study']==956 and scores['issued']==issue_pin
    assert issued['parent']==PARENT and scores['previous']==SCORE and previous['issued']==PARENT
    assert parent['parent']==parent_audit.PARENT and factor['parent']==factors.PARENT
    assert hist['parent']==prior.PARENT and start897['parent']==previous_audit.PARENT and latent['parent']==surface.PARENT and controls['parent']==context.PARENT and scores['outcomes']==v.PINS['nci_unmeasured_scored']
    v.checked(Path('scripts/systems_growth_covariance.py'),issued['code'])
    v.checked(Path('scripts/systems_growth_covariance_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_covariance_plan.md'),issued['plan'])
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
        for root,ledger in [(v.OUT,recovery),(context.prior.ROOT,transport),(context.OUT,controls),(surface.OUT,latent),(previous_audit.OUT,start897),(prior.OUT,hist),(factors.OUT,factor),(parent_audit.OUT,parent),(calendar_check.OUT,calendar),(previous_check.OUT,interactions)]:
            files.append(v.checked(root/'issued'/(site+'.npz'),ledger['files'][site+'.npz']))
        labels,parts = [],[]
        for file in files+[v.checked(geometry.OUT/'issued'/(site+'.npz'),before['files'][site+'.npz'])]:
            with np.load(file) as z:
                np.testing.assert_array_equal(z['ids'],rows.center)
                parts.append(z['values'])
                labels.extend(z['names'].tolist())
        p = np.column_stack(parts)
        assert p.shape==(n,336) and labels[-1]=='geometry951'
        with np.load(historical(site,'bank')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            np.testing.assert_array_equal(z['names'][:169],labels[:169])
            np.testing.assert_array_equal(z['values'][:,:169],p[:,:169])
            labels = labels[:-1]+['old231.'+k for k in z['names'][169:]]+labels[-1:]
            p = np.column_stack([p[:,:-1],z['values'][:,169:],p[:,-1]])
        assert p.shape==(n,664) and len(labels)==664
        with np.load(verified[site+'.npz']) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            p = np.column_stack([p,z['values']])
            labels.extend(z['names'].tolist())
        assert p.shape==(n,673) and labels[-1]=='covariance956'
        validation[site] = support(site,verified,p,labels,hist)
        single = rows.pair.isin([k for k,g in rows.groupby('pair') if len(set(g.line))==1]).to_numpy()
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            y = z['values']
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            keep = {'single':single,'multiple':~single}.get(view,np.ones(n,bool))
            results[key] = replay(key,rows[keep],y[keep],p[keep],labels,scores,previous,shared)
    passed = {}
    terms = ['anchor','middle956','conditional956','independent956','reversed956','matched']
    for view in ('date','single','multiple'):
        current = {k:all(g['ci']['0.975'][0]>0 and g['negative']==0
                    for g in (scores['panels'][s+'_'+view]['groups'][k] for s in ('FG','FF')))
                   for k in ('all',*terms)}
        current['attribution'] = all(current[k] for k in terms)
        passed[view] = current
    assert passed==scores['passed']
    record = dict(study=956,issued=issue_pin,scores=score_pin,passed=passed,panels=results,
                  shared=[names[i] for i in shared],support=validation,
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (OUT/'verification.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main(*sys.argv[1:])
