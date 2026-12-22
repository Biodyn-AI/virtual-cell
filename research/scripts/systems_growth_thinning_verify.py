"""988. Independently validate the line support, thinned records, learned forecasts and scores."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from scripts import systems_growth_neighbors_verify as pre

v,parent,earlier = pre.v,pre.parent,pre.earlier
OUT = pre.OUT.with_name('2026-12-19-systems-growth-thinning')
ISSUED = 'c745d122572fd3b3d5342c9fc34abfe793cfb3e69c24aaae131255b2d33499c5'
PRIOR = '648b6869961bc4158a0585ab5152df944efc1ab0acf36e66bb43b6b52eba530f'
NAMES = ['visible988','hidden988','raw988','hard988','unthinned988','binary988',
         'previous988','low988','partner988','thinning988']
KEYS = ['all','previous']+['984_'+k for k in pre.KEYS]+['singles','controls','matched','new_matched']


def registry(labels):
    base,members,old = pre.registry(labels[:719])
    first = sorted(members[j][0] for j in old[-4])
    members += [(k,) for k in range(719,728)]
    for j in range(718,728):
        members.extend((i,j) for i in first)
        first.append(j)
    members.append((728,))
    names = ['+'.join(labels[i] for i in row) for row in members]
    def include(pool):
        return np.array([j for j,m in enumerate(members) if pool.issuperset(m)])
    seen = set(first)
    singles = np.array([j for j,m in enumerate(members) if len(m)==1 and m[0] in seen])
    matched = {i for j in old[-2] for i in members[j]}|{718}
    recent = {labels.index(k) for k in NAMES[2:-1]}
    return names,members,[np.arange(len(names)-1),np.arange(len(base)),*old,
            singles,include(set(range(719,728))),include(matched|recent),include(recent)]


def rates(history,query):
    def orient(frame):
        a,b = frame[['first','second','dose_a','line']],frame[['second','first','dose_b','line']]
        return pd.concat([a,b.set_axis(a.columns,axis=1)],ignore_index=True)
    records,look = orient(history).drop_duplicates(),orient(query)
    def partner_count(keys):
        total = records.groupby(keys).second.nunique()
        identifiers = pd.MultiIndex.from_frame(look[keys])
        n = total.reindex(identifiers,fill_value=0).to_numpy()
        required = keys+['second']
        present = pd.MultiIndex.from_frame(look[required]).isin(pd.MultiIndex.from_frame(records[required]))
        return n-present
    n = partner_count(['first','dose_a'])
    k = partner_count(['first','dose_a','line'])
    return (k/np.maximum(1,n)).reshape(2,-1).T


def thinned(history,query,grids,start,z):
    n = len(history)
    frame = pd.concat([history,query],ignore_index=True)
    split = pre.folds(history,query)
    np.testing.assert_array_equal(split,z['fold'])
    swap = frame['first'].astype(str)>frame.second.astype(str)
    a,b = frame.dose_a.to_numpy(),frame.dose_b.to_numpy()
    index = pd.MultiIndex.from_arrays([frame.pair,np.where(swap,b,a),np.where(swap,a,b)])
    group,keys = pd.factorize(index,sort=True)
    line,levels = pd.factorize(frame.line,sort=True)
    assert len(set(line[:n]))==len(levels)
    partitions = pd.Series(split).groupby(group)
    assert partitions.nunique().max()==1
    assignment = partitions.first().to_numpy()
    singles = frame[['a0','a1','a2','b0','b1','b2']].to_numpy().reshape(-1,2,3)
    left,right = singles[:,0,:,None],singles[:,1,None,:]
    low = np.minimum(left,right)
    ref = np.where(low<0,low,np.minimum(left,100.)*np.minimum(right,100.)*.01)
    lo,hi = singles[:n].min(1),singles[:n].max(1)
    delta = grids-ref[:n]
    symmetric = np.stack([(delta[:,i,j]+delta[:,j,i])/2 for i in range(3) for j in range(3)],axis=1)
    records = pd.DataFrame(np.column_stack([lo,hi,symmetric,ref[:n,1,1]]))
    medians = records.groupby([group[:n],line[:n]]).median()
    raw = medians.reindex(pd.MultiIndex.from_product([range(len(keys)),range(len(levels))]))
    tensor = raw.to_numpy().reshape(len(keys),len(levels),16)
    focus = np.unique(group[n:])
    np.testing.assert_array_equal(focus,z['focus'])
    distance = pre.independent_distances(tensor,focus)[-1]
    matches = z['neighbors'][-1]
    blocks = []
    for stride in (1,2,4):
        subset = matches[:,np.arange(matches.shape[1])%stride==0]
        for j,sources in enumerate(subset):
            assert not (assignment[focus[j]]==assignment[sources[sources>=0]]).any()
        block = pre.expose(tensor,subset,distance,group[n:],line[n:],ref[n:,1,1],start)
        blocks.append(block)
    return np.stack(blocks)


def inputs(site,phase,path,previous):
    frame = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl'))
    assert frame.loc[frame.newplate,'response'].isna().all()
    source = frame.loc[~frame.newplate]
    if phase=='development':
        labels = source.experiment+'/'+source.plate
        held = labels.map({label:int.from_bytes(hashlib.sha256(
            ('nci-archive-design-'+label).encode()).digest()[:8],'big')%6==0 for label in labels.unique()})
        history = source[~held]
        excluded = set(zip(history.line,history.pair))
        query = source[held & ~np.array([k in excluded for k in zip(source.line,source.pair)])]
    else:
        history,query = source,frame[frame.newplate]
    for keys in [('experiment','plate'),('line','pair')]:
        assert set(history[list(keys)].itertuples(index=False,name=None)).isdisjoint(
            query[list(keys)].itertuples(index=False,name=None))
    wells = ['r'+str(i) for i in range(4)]+['center']+['r'+str(i) for i in range(4,8)]
    assert set(history[wells].to_numpy().ravel()).isdisjoint(query[wells].to_numpy().ravel())
    with np.load(earlier.audit.audit.historical(site,'history')) as f:
        ids = f['ids']
        np.testing.assert_array_equal(ids.reshape(-1,9),source[wells])
        grids = f['growth'][pd.Index(source.center).get_indexer(history.center)]
        np.testing.assert_array_equal(grids[:,1,1],history.response)
    feature = earlier.FEATURE
    original = v.OLD/('nci_replicates_historical_'+feature[:12])/'data'
    ledger = v.checked(original/'historical.sha256',feature)
    pins = {row[66:]:row[:64] for row in ledger.read_text().splitlines()}
    def archive(suffix):
        name = '2026-12-17-nci-replicates/'+site+'_'+phase+suffix
        return v.checked(original/name,pins[name])
    with np.load(archive('.npz')) as z:
        np.testing.assert_array_equal(z['ids'],query.center)
        x = np.hstack((np.load(archive('_base0.npy')),z['starts'].T,
                       np.sort(z['middle'],axis=1)[:,::-1]))
        if phase=='development':
            np.testing.assert_array_equal(z['y'],query.response)
        else:
            assert 'y' not in z
    w = (.5/query.pair.nunique())/query.groupby('pair').pair.transform('size').to_numpy()
    with np.load(previous) as z,np.load(path) as current:
        np.testing.assert_array_equal(z['support'],history.center)
        np.testing.assert_array_equal(z['ids'],query.center)
        np.testing.assert_array_equal(x[:,84],z['start'])
        np.testing.assert_array_equal(current['ids'],query.center)
        np.testing.assert_array_equal(current['donors'],z['donors'])
        np.testing.assert_array_equal(current['views'][0],z['features'][-1])
        views = current['views']
        rates_gap = v.near(rates(history,query),current['rates'])
        feature_gap = 0.
        if phase=='development':
            feature_gap = v.near(thinned(history,query,grids,x[:,84],z),views)
        record = dict(feature_gap=feature_gap,support_gap=rates_gap,records=len(query),
                      absent=[int((block[:,11]==0).sum()) for block in views])
        print('Reconstructed',site,phase,record,flush=True)
        return x,w,query.response.to_numpy(),views,record



def refit(files,old):
    torch.set_num_threads(1)
    cases = [site+'_'+phase for phase in ('development','held') for site in ('FF','FG')]
    x,w,outcomes,z,reports = zip(*(inputs(*key.split('_'),files[key+'.npz'],old[key+'.npz'])
                                   for key in cases))
    features = np.vstack(x)
    blocks = np.concatenate(z[:2],axis=1)
    full = np.vstack([blocks[0],z[2][0],z[3][0]])
    weights = np.concatenate(w[:2])
    n = len(weights)
    assert np.isnan(np.concatenate(outcomes[2:])).all()
    y = (np.concatenate(outcomes[:2])-features[:n,84])/10.
    q1,med,q3 = np.quantile(np.hstack([features[:n],full[:n]]),[.25,.5,.75],axis=0)
    with np.load(files['FF.npz']) as left,np.load(files['FG.npz']) as right:
        expected = np.concatenate([left['activation'],right['activation']],axis=1)
    gaps = []
    for i,copies in enumerate([1,3]):
        extra = np.vstack([*blocks[:copies],full[n:]])
        core = np.vstack([np.tile(features[:n],(copies,1)),features[n:]])
        scaled = np.arcsinh((np.hstack([core,extra])-med)/np.maximum(q3-q1,1.))
        x = np.column_stack([scaled,np.ones(len(scaled))])
        x[extra[:,11]==0,88:] = 0.
        active = np.mean([pre.fit(x,np.tile(y,copies),np.tile(weights,copies)/copies,seed)
                          for seed in range(9880,9883)],axis=0)
        gap = v.near(features[n:,[84]]+10*active.T,expected[i])
        gaps.append(gap)
        print('Refitted',copies,gap,flush=True)
    return dict(panels=dict(zip(cases,reports)),calibration=gaps)


def forecast(site,rows,labels,p,files):
    with np.load(files[site+'_held.npz']) as inputs,np.load(files[site+'.npz']) as issued:
        np.testing.assert_array_equal(rows.center,issued['ids'])
        np.testing.assert_array_equal(inputs['donors'],issued['donors'])
        assert issued['names'].tolist()==NAMES
        high = inputs['rates'].sum(1)>=17./9-1.e-14
        np.testing.assert_array_equal(high,issued['active'])
        def get(name):
            return p[:,labels.index(name)]
        low = get('low979')
        anchor = np.where(high,.5*(get('linear979')+get('uncorrected979')),low)
        shown,blank = issued['activation'].transpose(2,1,0)
        plain,train = ((shown-blank)/2.).T
        n,k = inputs['donors'],inputs['views'][0,:,11]
        weight = (n*k)/((n+8.)*(k+8.))
        delta = get('neighbors984')-get('switch984')
        predicted = np.column_stack([shown[:,1],blank[:,1],anchor+delta,
              np.where(k>0,anchor+delta,anchor),anchor+plain*weight,anchor+train,
              get('switch984')+weight*train,low+weight*train,anchor,anchor+weight*train])
        values = issued['values']
        np.testing.assert_array_equal(values[k==0,-1],anchor[k==0])
        np.testing.assert_array_equal(shown[k==0],blank[k==0])
        record = dict(gap=v.near(predicted,values),unsupported=int(sum(k==0)),
                      high=int(sum(high)),median_weight=float(np.median(weight)),
                      median_change=float(np.median(abs(values[:,-1]-anchor))))
        return np.column_stack([p,values]),high,record,n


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
    for study in [979,'974L',974,968,956,951,946]:
        fixed_keys.append('previous'+str(study))
        fixed.append(picks[0,2*len(fixed_keys)-3])
    fixed_keys += ['leaderFF','leaderFG','anchor','coverage']
    fixed.extend(names.index(k) for k in ['old231.dose_ordered+geometry951','pair891+pool933',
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
                  draws=len(w)-nd,fixed_draws=len(long),omissions=nd-1,secondary=additional)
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
    points,best = parent.recover(frame.pair,y,p,w,members,groups,legacy,current,718)
    checked = recheck(frame,y,p,labels,current,legacy,scores['panels'][key],w,points,best,
                      bank,tags,third,coverage,shared)
    weights = w[0]
    prior_winner = members[current['winners'][0,1]]
    prior_loss = abs(y-p[:,prior_winner].mean(1))
    by_branch = []
    for select in (~chosen,chosen):
        mass = weights*select
        by_branch.append(dict(wells=int(select.sum()),pairs=int(frame.loc[select,'pair'].nunique()),
                              mass=float(mass.sum()),low=float(mass@abs(p[:,700]-y)),
                              start=float(mass@abs(p[:,-2]-y)),nominee=float(mass@abs(p[:,-1]-y)),
                              prior=float(mass@prior_loss)))
    low,high = by_branch
    v.near(low['nominee']+high['nominee'],points[-1])
    v.near(low['prior']+high['prior'],points[current['winners'][0,1]])
    print('Replayed',key,checked['contrast_gap'],flush=True)
    return dict(**checked,branches=by_branch)


def main(issue_pin,score_pin):
    assert __debug__
    root = pre.OUT
    v.checked(root/'SHA256SUMS','679e51fd6fecc5b4843b1b668fc473520547c11725777cc8e8805c1ab320f002')
    review = json.loads(v.checked(root/'verification.json',
          '17ccfb1fbf85fa7cb3c2c04e5a5521d30dff89f944b04a5b23efaeb99e416ea4').read_text())
    assert review['scores']==PRIOR and review['issued']==ISSUED
    v.checked(Path(pre.__file__),review['reviewer'])
    previous = json.loads(v.checked(root/'scores/summary.json',PRIOR).read_text())
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issuer = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    assert scores['study']==issuer['study']==988 and scores['issued']==issue_pin
    assert scores['previous']==PRIOR and issuer['parent']==ISSUED
    assert scores['outcomes']==v.PINS['nci_unmeasured_scored']
    assert issuer['history']==earlier.audit.audit.ARCHIVE and issuer['plan']==scores['plan']
    v.checked(Path('scripts/systems_growth_thinning.py'),issuer['code'])
    v.checked(Path('scripts/systems_growth_thinning_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_thinning_plan.md'),issuer['plan'])
    scores_by_site = []
    for site in ('FF','FG'):
        file = site+'_date.npz'
        with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
            scores_by_site.append(z['mae'])
    shared = v.common_points(*scores_by_site,*(min(x[:78137]) for x in scores_by_site))
    print('Joint point improvements',len(shared),flush=True)
    record = dict(study=988,issued=issue_pin,scores=score_pin,panels={},forecasts={},
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    outputs = {k:v.checked(OUT/'issued'/k,h) for k,h in issuer['files'].items()}
    packets = []
    pin = ISSUED
    for folder in [root/'issued',parent.OUT/'issued',earlier.OUT/'linked/issued',earlier.OUT/'issued',earlier.audit.OUT/'issued']:
        issued = json.loads(v.checked(folder/'issued.json',pin).read_text())
        packets.append({k:v.checked(folder/k,h) for k,h in issued['files'].items()})
        pin = issued['parent']
    assert pin==earlier.audit.PARENT
    record['training'] = refit(outputs,packets[0])
    older = earlier.audit.chain(pin)
    for site in ('FG','FF'):
        file = site+'.npz'
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        labels,p = earlier.audit.estimates(site,rows,older,packets[4])
        for files in [packets[3],packets[2],packets[1],packets[0]]:
            with np.load(files[file]) as z:
                np.testing.assert_array_equal(rows.center,z['ids'])
                p = np.column_stack([p,z['values']])
                labels.extend(z['names'].tolist())
        p,chosen,check,n = forecast(site,rows,labels,p,outputs)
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
    terms = ['matched','partner988','hard988','unthinned988','binary988']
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
