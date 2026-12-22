"""968. Rebuild historical membership and edge profiles, then audit every score."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scripts import systems_growth_covariance_verify as audit
from scripts.systems_growth_heterogeneity_verify import folds, context, v

OUT = audit.OUT.with_name('2026-12-19-systems-growth-edges')
PARENT = 'b200e956e3a6e224939a4bbb538148e2eb8121aa4115397f16b7f4a4da59ff15'
SCORE = '69d7708f885992fc8a2c9afa20351af7ae635f389cc3eb6568a20210f17d20ee'
KEYS = ['all','previous']+['956_'+k for k in audit.KEYS]+['singles','controls','matched','new_matched']
GRID = audit.GRID


def field(labels):
    base_names,entries,earlier = audit.field(labels[:673])
    first = [m[0] for m in entries if len(m)==1 and
             (m[0]<335 or labels[m[0]] in GRID or 663<=m[0]<672)]
    assert len(first)==348
    entries.extend((i,) for i in range(673,681))
    for j in range(672,681):
        entries.extend((k,j) for k in first+list(range(672,j)))
    entries.append((681,))
    names = ['+'.join(labels[i] for i in m) for m in entries]
    def include(pool):
        return np.array([j for j,m in enumerate(entries) if pool.issuperset(m)])
    seen = set(first+list(range(672,681)))
    singles = np.array([j for j,m in enumerate(entries) if len(m)==1 and m[0] in seen])
    earlier_full = {labels.index(k) for k in ['visible951','summary951','uncoupled951',
                    'reversed951','tree951','geometry951','visible956','conditional956',
                    'independent956','reversed956','tree956','covariance956']}
    new = {labels.index(k) for k in ['visible968','high968','no_pair968','shifted968','tree968']}
    return names,entries,[np.arange(len(names)-1),np.arange(len(base_names)),*earlier,
            singles,include(set(range(673,681))),include(earlier_full|new),include(new)]


def channel(raw,grids,keys,shift,other,fold,position):
    """Build both orientations independently. Use a labeled join, explicit
    within-group centering for the spread and direct shrinkage to the singles.
    """
    n = len(grids)
    y = np.vstack([grids[:,:,position],grids[:,position,:]])
    if position==1:
        y = y[:,[1,1,1]]
    partner = np.r_[raw[:n,1,position],raw[:n,0,position]]
    p = partner.clip(50.,150.)/100.
    z = np.where(y<=0,y,np.where(y<=130.,y*(2.-p[:,None]),y+130.*(1.-p[:,None])))
    reliability = 625./(625.+(partner-100.)**2)
    hist = np.r_[0:n,len(raw):len(raw)+n]
    table = pd.DataFrame(z.clip(-100.,160.),columns=['lo','center','hi'])
    table['weight'] = reliability
    table['key'] = keys[hist]
    table['other'] = other[hist]
    both = np.vstack([raw[:,0],raw[:,1]])
    copies = [keys,shift] if position==0 else [keys]
    delta = [np.zeros((2*len(raw),5)) for _ in copies]
    for k in set(fold):
        destination = np.flatnonzero(np.tile(fold==k,2))
        retain = np.tile(fold[:n]!=k,2)
        med = table.loc[retain].groupby(['key','other']).median()
        w = med.weight
        total = w.groupby(level=0).sum()
        numer = med.iloc[:,:3].mul(w,axis=0).groupby(level=0).sum()
        residual = med.center-(numer.center/total).reindex(med.index,level=0)
        var = (residual**2*w).groupby(level=0).sum()/total
        lookup = numer.assign(w=total,sd=np.sqrt(var.where(var>=1.e-9,0.)))
        for out,new_keys in zip(delta,copies,strict=True):
            joined = lookup.reindex(new_keys[destination],fill_value=0.).to_numpy()
            estimate = (joined[:,:3]+2.*both[destination])/(2.+joined[:,3:4])
            out[destination,:3] = estimate-both[destination]
            out[destination,3] = joined[:,4]
            out[destination,4] = np.log(1.+joined[:,3])
            if position==1:
                out[:,[0,2]] = 0.
    return [t.reshape(2,len(raw),5).transpose(1,0,2) for t in delta]


def rebuild(history,query,grids,start,fold):
    np.testing.assert_array_equal(fold,folds(history,query))
    n = len(grids)
    frame = pd.concat([history,query],ignore_index=True)
    for keys in (['pair'],['experiment','plate']):
        assert history.assign(fold=fold[:n]).groupby(keys).fold.nunique().max()==1
    raw = frame[['a0','a1','a2','b0','b1','b2']].to_numpy().reshape(-1,2,3)
    drug = frame[['first','second']].astype(str).to_numpy()
    dose = frame[['dose_a','dose_b']].to_numpy()
    code,line_names = pd.factorize(frame.line,sort=True)
    ids = pd.MultiIndex.from_arrays([drug.T.ravel(),dose.T.ravel()]).factorize()[0]
    line = np.tile(code,2)
    key = line+len(line_names)*ids
    shifted = (line+1)%len(line_names)+len(line_names)*ids
    other = drug[:,::-1].T.ravel()
    parts = [m for j in (1,2,0) for m in channel(raw,grids,key,shifted,other,fold,j)]
    flip = drug[:,0]>drug[:,1]
    pairs = pd.MultiIndex.from_arrays([frame.pair,np.where(flip,dose[:,1],dose[:,0]),
                                      np.where(flip,dose[:,0],dose[:,1])]).factorize()[0]
    def expected(mid):
        smaller = mid.min(1)
        return np.where(smaller<0,smaller,np.minimum(mid,100.).prod(1)/100.)
    mid = raw[:,:,1]
    current = expected(mid[n:])
    summaries = []
    for features in parts:
        fitted = expected(mid+features[:,:,1])
        table = pd.Series(history.response.to_numpy()-fitted[:n]) if 'response' in history else pd.Series(grids[:,1,1]-fitted[:n])
        collapsed = table.groupby([pairs[:n],code[:n]]).median()
        mat = collapsed.unstack()
        mat = mat.reindex(np.unique(pairs[n:]))
        quantiles = mat.quantile([.1,.5,.9],axis=1).T
        quantiles['n'] = mat.count(axis=1)
        arr = quantiles.reindex(pairs[n:]).to_numpy()
        count = arr[:,-1].astype(int)
        arr[:,-1] = np.log1p(count)
        arr[count<3] = 0.
        order = np.argsort(mid[n:],axis=1)
        sorted_features = np.take_along_axis(features[n:],order[:,:,None],axis=1)
        tie = mid[n:,0]==mid[n:,1]
        sorted_features[tie] = sorted_features[tie].mean(1,keepdims=True)
        summaries.append(np.column_stack([sorted_features.reshape(len(query),10),
                                          fitted[n:]-start,fitted[n:]-current,arr]))
    hidden = summaries[2].copy()
    hidden[:,12:] = 0.
    return np.stack([*summaries[:2],hidden,summaries[3],summaries[2]]),count



def channel_gap(independent,saved):
    """Near zero, compare spreads in variance units to handle cancellation."""
    assert independent.shape==saved.shape
    columns = [3,8]
    measured = independent[...,columns]
    approximate = saved[...,columns]
    assert (measured>=0.).all() and (approximate>=0.).all()
    tiny = (measured<.001)&(approximate<.001)
    if tiny.any():
        np.testing.assert_allclose(measured[tiny]**2,approximate[tiny]**2,atol=1.e-10,rtol=0.)
    mask = np.ones_like(saved,dtype=bool)
    mask[...,columns] = ~tiny
    v.near(independent[mask],saved[mask])
    return float(np.max(abs(independent-saved)))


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
        with np.load(files[key]) as z, np.load(v.checked(audit.OUT/'issued'/key,hist['files'][key])) as earlier:
            np.testing.assert_array_equal(z['support'],history.center)
            np.testing.assert_array_equal(z['ids'],query.center)
            np.testing.assert_array_equal(earlier['start'],z['start'])
            with np.load(audit.historical(site,'history')) as f:
                columns = ['r'+str(i) for i in range(4)]+['center']+['r'+str(i) for i in range(4,8)]
                ids = f['ids']
                np.testing.assert_array_equal(ids.reshape(-1,9),source[columns])
                lookup = pd.Series(np.arange(len(source)),index=source.center)
                keep = lookup.loc[history.center].to_numpy()
                grids = f['growth'][keep]
                np.testing.assert_array_equal(grids[:,1,1],history.response)
            fold = folds(history,query)
            np.testing.assert_array_equal(fold,z['fold'])
            features,donors = rebuild(history,query,grids,z['start'],fold)
            np.testing.assert_array_equal(donors,z['donors'])
            np.testing.assert_array_equal(donors,earlier['donors'])
            gap = channel_gap(features,z['features'])
            centers = features[-1,:,[1,6]]
            one = query.groupby('pair').line.transform('nunique').to_numpy()==1
            counts[phase] = dict(feature_gap=gap,queries=len(query),history=len(history),
                median_donors=float(np.median(donors)),sparse=int((donors<3).sum()),
                no_edge=int((features[-1,:,[4,9]]==0).sum()),
                median_proxy_shift=float(np.median(abs(centers))),
                single_proxy_shift=float(np.median(abs(centers[:,one]))) if one.any() else None)
            print('Reconstructed grids',site,phase,flush=True)
    with np.load(files[site+'.npz']) as a:
        act = a['activation']
    assert act.shape==(5,2,len(pred))
    sparse = counts['held']['median_donors']<30
    blend = ['old231.dose_ordered','geometry951'] if sparse else ['pair891','pool933']
    anchor = pred[:,[labels.index(k) for k in blend]].mean(1)
    counts['held']['coverage'] = '+'.join(blend)
    corrected = anchor[:,None]+(act[:,0]-act[:,1]).T/2.
    v.near(corrected,pred[:,[675,676,677,678,681]])
    v.near(act[-1].T,pred[:,673:675])
    counts['held']['median_correction'] = float(np.median(abs(pred[:,-1]-anchor)))
    counts['held']['median_single_correction'] = float(np.median(abs(pred[one,-1]-anchor[one])))
    return counts


def replay(key,r,y,p,labels,scores,previous,shared,coverage):
    report = scores['panels'][key]
    with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
        saved = dict(f)
    names,members,roster = field(labels)
    assert len(names)==64225 and names==saved['names'].tolist()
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
    old_file = audit.OUT/'scores'/(key+'.npz')
    with np.load(v.checked(old_file,previous['files'][key+'.npz'])) as f:
        old_points = pd.Series(points,index=names).iloc[roster[1]]
        assert len(f['mae'])==len(old_points)==61048
        prior_gap = v.near(f['mae'],old_points.loc[f['names']])
    fixed = saved['winners'][0,[1,0,3,5]].tolist()
    fixed.extend(names.index(k) for k in ['old231.dose_ordered+geometry951','pair891+pool933',
                                         'no_noise897+raw906',coverage])
    individual = ['nci','recovery','susceptibility897','raw906','heterogeneity906','factors921',
                  'contextual933',*labels[309:335],*GRID,*labels[663:681]]
    fixed.extend(names.index(k) for k in individual)
    keys = KEYS+['previous_winner','expanded_winner','previous951','previous946','leaderFF',
                 'leaderFG','anchor','coverage']+individual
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




def chain(pin):
    # Follow the archived issue references backwards, independent of production imports.
    result = []
    for name in ['covariance','geometry','interactions','transfer','contextual','factors',
                 'heterogeneity','susceptibility','surface','context','transport','recovery']:
        folder = OUT.with_name('2026-12-19-systems-growth-'+name)/'issued'
        info = json.loads(v.checked(folder/'issued.json',pin).read_bytes())
        pin = info.get('parent')
        result.append((folder,info))
    assert [r['study'] for _,r in result]==[956,951,946,940,933,921,906,897,891,885,880,877]
    return result


def estimates(site,rows,earlier,verified):
    filename = site+'.npz'
    paths = [v.original('nci_vote_historical',site+'_issued.npz')]
    paths.extend(v.checked(folder/filename,info['files'][filename]) for folder,info in reversed(earlier))
    paths.append(verified[filename])
    labels,parts = [],[]
    for file in paths:
        with np.load(file) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            parts.append(z['values'])
            labels.extend(z['names'].tolist())
    p = np.column_stack(parts)
    assert p.shape==(len(rows),354) and labels[335]=='geometry951'
    with np.load(audit.historical(site,'bank')) as z:
        np.testing.assert_array_equal(z['ids'],rows.center)
        np.testing.assert_array_equal(z['names'][:169],labels[:169])
        np.testing.assert_array_equal(z['values'][:,:169],p[:,:169])
        labels[335:335] = ['old231.'+k for k in z['names'][169:]]
        p = np.column_stack([p[:,:335],z['values'][:,169:],p[:,335:]])
    assert p.shape==(len(rows),682) and labels[672]=='covariance956' and labels[-1]=='edges968'
    return labels,p


def main(issue_pin,score_pin):
    if not __debug__:
        raise ValueError('Assertions required')
    v.checked(Path(context.prior.__file__),'156f5e0d29f7be660147529719c992364c4375d60abcdefb29749db317233b5b')
    v.checked(Path(v.__file__),'4d83c1a75611bb816071d067abef61a09903a27130f53e6d79c8571690f50e04')
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issued = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    previous = json.loads(v.checked(audit.OUT/'scores/summary.json',SCORE).read_text())
    assert issued['study']==scores['study']==968 and scores['issued']==issue_pin
    assert issued['parent']==PARENT==previous['issued'] and scores['previous']==SCORE
    assert issued['history']==audit.ARCHIVE and scores['outcomes']==v.PINS['nci_unmeasured_scored']
    v.checked(Path('scripts/systems_growth_edges.py'),issued['code'])
    v.checked(Path('scripts/systems_growth_edges_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_edges_plan.md'),issued['plan'])
    verified = {k:v.checked(OUT/'issued'/k,h) for k,h in issued['files'].items()}
    earlier = chain(PARENT)
    point,limit = [],[]
    for site in ('FF','FG'):
        key = site+'_date'
        with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
            point.append(f['mae'])
            names = f['names'].tolist()
        limit.append(scores['panels'][key]['groups']['previous']['mae'])
    shared = v.common_points(*point,*limit)
    print('Joint point improvements',len(shared),flush=True)
    results,validation = {},{}
    for site in ('FG','FF'):
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        labels,p = estimates(site,rows,earlier,verified)
        validation[site] = support(site,verified,p,labels,earlier[0][1])
        coverage = validation[site]['held']['coverage']
        single = rows.pair.isin([k for k,g in rows.groupby('pair') if len(set(g.line))==1]).to_numpy()
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            y = z['values']
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            keep = {'single':single,'multiple':~single}.get(view,np.ones(len(y),bool))
            results[key] = replay(key,rows[keep],y[keep],p[keep],labels,scores,previous,shared,coverage)
    passed = {}
    terms = ['coverage','center968','high968','no_pair968','shifted968','matched']
    for view in ('date','single','multiple'):
        current = {k:all(g['ci']['0.975'][0]>0 and g['negative']==0
                    for g in (scores['panels'][s+'_'+view]['groups'][k] for s in ('FG','FF')))
                   for k in ('all',*terms)}
        current['attribution'] = all(current[k] for k in terms)
        passed[view] = current
    assert passed==scores['passed']
    record = dict(study=968,issued=issue_pin,scores=score_pin,passed=passed,panels=results,
                  shared=[names[i] for i in shared],support=validation,
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (OUT/'verification.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main(*sys.argv[1:])
