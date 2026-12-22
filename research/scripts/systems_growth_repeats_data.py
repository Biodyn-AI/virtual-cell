"""1016. Authenticate only single-agent covariates and separate date components."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell')
OUT = ROOT/'analyses/2026-12-19-systems-growth-repeats'
BACKUP = ROOT/'backups/2026-12-06-repeat-study/published_release_copies'
PLAN = 'bdb9c9ae97d884d4376bb0239772c6e22aaa6c26745a0f7e266916c6cf4a582a'
COV = 'd822bf046dd23f38dab36555aa65953a2c0623eb7924599caad127145584b72b'
REP = '7ba4c62bd2ef9cce481d04be2051872325e17670f7ec373d8a6e1061fdaba5d5'
READ = ['x0','x1','x2']


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def release(name,pin,manifest,prefix=''):
    root = BACKUP/(name+'_'+pin[:12])/'data'
    path = root/manifest
    assert digest(path)==pin
    pins = {k[66:]:k[:64] for k in path.read_text().splitlines()}
    def read(key):
        target = root/(prefix+key)
        assert not target.is_symlink() and digest(target)==pins[prefix+key]
        return target
    return read


def clock(source):
    # Some experiment IDs span several dates. Take the connected components.
    day = {k:k for k in source.date.unique()}
    groups = source[['date','ex']].drop_duplicates().groupby('ex').date.unique()
    links = groups[groups.map(len)>1]
    while True:
        before = day.copy()
        for dates in links:
            label = min(day[d] for d in dates)
            day.update({d:label for d in dates})
        if day==before:
            return source.date.map(day).to_numpy()


def fold(prefix,x):
    return int(hashlib.sha256(('1016-'+prefix+':'+str(x)).encode()).hexdigest()[:16],16)%4


def drugfold(x):
    return fold('drug',x)


def matches(t,test):
    order = t.date.map({k:hashlib.sha256(('1016-B:'+str(k)).encode()).digest() for k in t.date.unique()})
    ranked = t.assign(order=order).sort_values(['g','order'])
    hist = ranked[ranked.hide==0]
    if test:
        hidden = ranked[ranked.hide==1].drop_duplicates('g')
        first = pd.Series(hidden.index, index=hidden.g)
        i = hist.index[hist.g.isin(first.index)].to_numpy()
        j = t.g.iloc[i].map(first).to_numpy()
    else:
        hist = hist[hist.groupby('g').g.transform('size')>=2]
        i = hist.index.to_numpy()
        j = np.roll(i,-1)
        ends = hist.g.to_numpy()!=t.g.iloc[j].to_numpy()
        j[ends] = i[np.roll(ends,1)]
    idx = np.argsort(i)
    return i[idx],j[idx]


def stage(site,meta,old,history):
    coverage = {}
    with np.load(history(site+'_schedule.npz')) as z:
        a,b,units1,units2,order=z['a'],z['b'],z['au'],z['bu'],z['ids']
        ix=pd.Index(order[:,1])
    assert ix.is_unique
    for phase in ('development','held'):
        key=site+'_'+phase
        with np.load(old(phase+'/'+site+'_inputs.npz')) as z:
            support,query=z['training_ids'],z['ids']
            readings=np.vstack([z['x'][:,:6],z['q'][:,:6]])
        allids=np.r_[support,query]
        index=ix.get_indexer(allids)
        assert np.all(index>=0) and np.isfinite(readings).all()
        m=len(support)
        rows=meta.loc[allids]
        assert rows.site.eq(site).all()
        for i in range(3):
            part=meta.loc[order[index,i]]
            np.testing.assert_array_equal(part[['experiment','line','first','second','lot1','lot2']].to_numpy(),rows[['experiment','line','first','second','lot1','lot2']].to_numpy())
            np.testing.assert_array_equal(part.a,a[index,i])
            np.testing.assert_array_equal(part.b,b[index,i])
            np.testing.assert_array_equal(part.au,units1[index])
            np.testing.assert_array_equal(part.bu,units2[index])
        roster=pd.read_csv(old(phase+'/'+site+'_roster.csv.gz'),dtype={'first':str,'second':str})
        np.testing.assert_array_equal(roster.center,query)
        np.testing.assert_array_equal(rows.iloc[m:][['experiment','line','first','second','date']].to_numpy(),roster[['experiment','line','first','second','date']].to_numpy())
        def role(j):
            u,v,compound,lot=[(units1,a,'first','lot1'),(units2,b,'second','lot2')][j]
            frame=pd.DataFrame(dict(line=rows.line.to_numpy(),drug=rows[compound].to_numpy(),
                       lot=rows[lot].to_numpy(),unit=u[index],low=v[index,0],mid=v[index,1],high=v[index,2],
                       ex=rows.experiment.to_numpy(),date=rows.date.to_numpy(),x0=readings[:,3*j],x1=readings[:,3*j+1],x2=readings[:,3*j+2]))
            return frame
        A,B=role(0),role(1)
        cols=['line','drug','lot','unit','low','mid','high']
        source=pd.concat([A[:m],B[:m]],ignore_index=True).drop_duplicates()
        current=pd.concat([A[m:],B[m:]],ignore_index=True)
        assert not source.duplicated(cols+['ex']).any()
        assert not source.isna().any().any()
        exact=source.groupby(cols+['date'],as_index=False)[READ].median()
        counts=exact.groupby(cols).size().reindex(pd.MultiIndex.from_frame(current[cols]),fill_value=0).to_numpy()
        same=pd.MultiIndex.from_frame(current[cols+['date']]).isin(pd.MultiIndex.from_frame(exact[cols+['date']]))
        n=counts-same.astype(int)
        # Studies match identity and schedule, exclude source experiment then query date.
        other_date_counts=source.groupby(cols+['date']).size()
        ids = pd.MultiIndex.from_frame(current[cols+['ex']])
        lookup = source.set_index(cols+['ex']).date.reindex(ids)
        different = lookup.notna().to_numpy()&(lookup.to_numpy()!=current.date.to_numpy())
        pos = np.flatnonzero(different)
        if len(pos):
            adjustment=current.iloc[pos][cols].copy()
            adjustment['date']=lookup.iloc[pos].to_numpy()
            n[pos] -= (other_date_counts.reindex(pd.MultiIndex.from_frame(adjustment)).to_numpy()==1)
        with np.load(history(key+'_history.npz')) as z:
            np.testing.assert_array_equal(query,z['ids'])
            np.testing.assert_array_equal(n.reshape(2,-1).T,z['matched'][:,:,4])
        major=np.argmax(readings[m:,[1,4]],axis=1)
        use=major*len(query)+np.arange(len(query))
        high=readings[m:,[1,4]].max(1)>110
        one=(roster.groupby('pair').line.transform('nunique')==1).to_numpy()
        old_counts=pd.read_csv(history(key+'_coverage.csv')).set_index('subset')
        for k,r in [('all',np.ones(len(query),bool)),('high',high),('single_high',one&high)]:
            j=use[r]
            assert (n[j]>0).sum()==old_counts.loc[k,'higher_other_date']
            u=current.iloc[j]
            coverage[key+'_'+k] = dict(rows=len(j),other_dates=[int(sum(n[j]>=t)) for t in (1,2,3)],
                both=int(sum(n.reshape(2,-1)[:,r].min(0)>0)),drugs=u.drug.nunique(),dates=u.date.nunique(),
                schedules=len(u[cols].drop_duplicates()),exposure_dates=len(u[cols+['date']].drop_duplicates()))
        if phase=='development':
            table = exact.copy()
            table['g'] = table.groupby(cols).ngroup()
            table['fold'] = table.drug.map({k:drugfold(k) for k in table.drug.unique()})
            source['day'] = clock(source)
            by_date = source.drop_duplicates('date').set_index('date').day
            table['day'] = table.date.map(by_date)
            table['hide'] = (table.day.map({k:fold('date',k) for k in table.day.unique()})==0).astype(int)
            assert source.groupby('ex').day.nunique().max()==1
    return table,coverage


def support(t):
    i,j = matches(t,True)
    train,_ = matches(t,False)
    assert set(t.day.iloc[train]).isdisjoint(t.day.iloc[j])
    assert np.all(t.g.iloc[i].to_numpy()==t.g.iloc[j].to_numpy())
    def numbers(ids):
        a,b = t.iloc[i[ids]],t.iloc[j[ids]]
        return dict(rows=len(a),schedules=a.g.nunique(),lines=a.line.nunique(),drugs=a.drug.nunique(),
                    source_components=a.day.nunique(),target_components=b.day.nunique())
    high = t.x1.iloc[i].to_numpy()>110.
    full,tail = numbers(np.ones_like(high)),numbers(high)
    fits = []
    pool = t.iloc[train]
    for k in range(4):
        subset = pool[pool.fold!=k]
        assert set(subset.drug).isdisjoint(t.loc[t.fold==k,'drug'])
        fits.append(dict(rows=len(subset),schedules=subset.g.nunique(),drugs=subset.drug.nunique(),
                         high=int((subset.x1>110.).sum())))
    worst = sum(sorted(pool.fold.value_counts().tolist())[:2])
    ok = (full['schedules']>=200 and tail['schedules']>=30 and full['target_components']>=8
          and full['lines']>=8 and full['drugs']>=12 and min(q['schedules'] for q in fits)>=300)
    return dict(eligible=bool(ok),all=full,high=tail,folds=fits,two_fold_min=worst,
                training_dates=pool.date.nunique(),repeated=pool.g.nunique(),historical_days=len(t))


def sources():
    old = release('nci_unmeasured_issued',COV,'release.sha256')
    history = release('nci_replicates_historical',REP,'historical.sha256','2026-12-17-nci-replicates/')
    meta = pd.read_pickle(old('meta.pkl'))
    assert set(meta.columns)=={'site','experiment','plate','line','first','second','a','b','au','bu','lot1','lot2','date','valid','record'}
    for site in ('FF','FG'):
        yield site,*stage(site,meta,old,history)


def write(path,record):
    with path.open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')
    print(digest(path),flush=True)


def main():
    assert __debug__ and digest(Path('docs/systems_growth_repeats_plan.md'))==PLAN
    sites,files = {},{}
    for site,t,c in sources():
        info = support(t)
        print(site,info,flush=True)
        sites[site] = dict(coverage=c,design=info)
        # Keep identifiers and only visible readings. Never issue withheld curves.
        path = OUT/(site+'_visible.csv.gz')
        t.loc[t.hide==1,READ] = np.nan
        t.to_csv(path,index=False,compression=dict(method='gzip',mtime=0))
        files[path.name] = digest(path)
    write(OUT/'support.json',dict(study=1016,covariates=COV,repeats=REP,plan=PLAN,
          script=digest(Path(__file__)),files=files,sites=sites))


if __name__=='__main__':
    main()
