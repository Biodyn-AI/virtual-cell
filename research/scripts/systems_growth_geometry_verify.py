"""951. Independently solve dose regressions, calibrated shift and full comparison."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from scripts import systems_growth_interactions_verify as previous_check
from scripts.systems_growth_heterogeneity_verify import previous_audit, surface, context, v

calendar_check = previous_check.previous_check
parent_audit = previous_check.parent_audit
prior = parent_audit.prior
factors = parent_audit.parent_audit
OUT = v.ROOT/'analyses/2026-12-19-systems-growth-geometry'
PARENT = '1b420ffb676477912f9a95e9929453490e2c8240c4a764f61c1d01d146ac2051'
SCORE = 'a83f8ef9b36dac54a85405b84dab4d5d37b6a7e49e2596db3cac85ee3e95aade'
KEYS = ['all','previous','all327','singles','controls','pre_shift','before_grid','old231','grid231','matched']
GRID = ['old231.'+k for k in ('dose_half','dose_ordered','dose_equal','forest_grid')]
ARCHIVE = '05fbe2405d108e416efc0055214dbcce03d15b43565856e78250163e6ced275a'


def historical(site,kind):
    path = v.ROOT/'backups/2026-12-06-repeat-study/published_release_copies/nci_dose_history_historical_05fbe2405d10/data'
    manifest = v.checked(path/'historical.sha256',ARCHIVE)
    keys = {k:h for h,k in (r.split('  ') for r in manifest.read_text().splitlines())}
    filename = site+'_'+kind+'.npz'
    return v.checked(path/filename,keys[filename])


def field(labels):
    entries = v.field(labels[:335]+labels[-1:])[1][:-1]
    direct = [labels.index(k) for k in GRID]
    entries.extend((i,) for i in range(335,663))
    entries.extend((a,b) for a in range(335) for b in direct)
    entries.extend((direct[0],b) for b in direct[1:])
    entries.append((len(labels)-1,))
    names = ['+'.join(labels[i] for i in members) for members in entries]
    def previous(n):
        return [i for i,p in enumerate(entries) if max(p)<n-1 or p==(n-1,)]
    def include(pool):
        allowed = set(pool)
        return [i for i,p in enumerate(entries) if all(j in allowed for j in p)]
    unique = [j for j,p in enumerate(entries) if len(p)==1 and (p[0]<335 or p[0] in direct)]
    old231 = [j for j,p in enumerate(entries) if len(p)==1 and (p[0]<169 or 335<=p[0]<663)]
    only = list(direct)
    for i,name in enumerate(GRID[1:],1):
        for other in GRID[i+1:]:
            for weight in ('','25:','75:'):
                only.append(labels.index('old231.'+weight+name[7:]+'+'+other[7:]))
    same_info = [labels.index(k) for k in ('visible951','summary951','uncoupled951','reversed951','tree951')]
    strata = [range(len(entries)-1),previous(327),include(range(327)),unique,include(range(327,335)),
               previous(318),include(range(335)),old231,include(only),include(same_info)]
    return names,entries,[np.array(g) for g in strata]


def recover(x,y,q,start):
    """Solve the augmented regressions by least squares rather than normal equations."""
    n = len(x)
    def expectation(a,b):
        lower = np.minimum(a,b)
        return np.where(lower<0,lower,np.minimum(a,100.)*np.minimum(b,100.)/100.)
    def coords(x):
        a,b = np.arcsinh((100.-x)/25.).transpose(1,2,0)
        return np.column_stack([a[1],b[1],a[1]*b[1],a[0],a[2],b[0],b[2]])
    center = coords(x)
    X = center-center.mean(0)
    query = coords(q)-center.mean(0)
    middle = y[:,1,1]-expectation(x[:,0,1],x[:,1,1])
    offset = expectation(q[:,0,1],q[:,1,1])+middle.mean()-start
    relative,delta = [],[]
    for i in range(3):
        for j in range(3):
            if (i,j)==(1,1):
                continue
            a,b = x[:,0,i],x[:,1,j]
            v,w = np.arcsinh((100.-np.stack([a,b]))/25.)
            relative.append(np.column_stack([v,w,v*w])-center[:,:3])
            delta.append(y[:,i,j]-expectation(a,b)-middle)
    answer = []
    for mode in range(5):
        # Rows are grouped by dose cell here. The last rows implement ridge priors.
        mat = np.zeros((9*n+21,18))
        vec = np.zeros(len(mat))
        mat[:n,:7] = X
        vec[:n] = middle-middle.mean()
        mat[-21:-3,:] = np.diag(np.sqrt([6.]*7+[2.]*11))
        if mode:
            mat[n:9*n,10:] = np.eye(8).repeat(n,axis=0)/np.sqrt(8.)
            vec[n:9*n] = np.concatenate(delta[::-1] if mode==3 else delta)/np.sqrt(8.)
        if mode>=2:
            mat[n:9*n,7:10] = np.vstack(relative)/np.sqrt(8.)
        if mode>=3:
            mat[-3:,:3] = np.sqrt(6.)*np.eye(3)
            mat[-3:,7:10] = -mat[-3:,:3]
        coeff = np.linalg.lstsq(mat,vec,rcond=None)[0]
        shift = query@coeff[:7]
        rms = np.linalg.norm(X@coeff[:7]-vec[:n])/np.sqrt(n)
        const = np.r_[rms,np.log(n+1.),coeff[:3],coeff[7:]]
        answer.append(np.column_stack([offset,shift,offset+shift,np.tile(const,(len(q),1))]))
    return np.array(answer)


def rebuild(history,query,grids,start,reference,counts):
    n = len(history)
    frame = pd.concat([history,query],ignore_index=True)
    flipped = frame['first'].astype(str).to_numpy()>frame.second.astype(str).to_numpy()
    singles = frame[['a0','a1','a2','b0','b1','b2']].to_numpy().reshape(-1,2,3).copy()
    singles[flipped] = singles[flipped,::-1]
    grids[flipped[:n]] = grids[flipped[:n]].swapaxes(1,2)
    a,b = frame.dose_a.to_numpy(),frame.dose_b.to_numpy()
    first = frame['first'].astype(str)
    second = frame.second.astype(str)
    keys = pd.DataFrame(dict(left=np.where(flipped,second,first),right=np.where(flipped,first,second),
                         low=np.where(flipped,b,a),high=np.where(flipped,a,b)))
    slot = pd.factorize(pd.MultiIndex.from_frame(keys))[0]
    panel = pd.DataFrame(np.column_stack([singles[:n].reshape(-1,6),grids.reshape(-1,9)]))
    collapsed = panel.groupby([slot[:n],history.line.to_numpy()]).median()
    matched = collapsed.groupby(level=0).indices
    donors = collapsed.to_numpy()
    features = np.zeros_like(reference)
    size = np.zeros(len(start))
    for k,j in pd.Series(slot[n:]).groupby(slot[n:]).indices.items():
        i = matched.get(k,[])
        size[j] = len(i)
        if len(i)>=3:
            features[:,j] = recover(donors[i,:6].reshape(-1,2,3),donors[i,6:].reshape(-1,3,3),
                                    singles[n+j],start[j])
    np.testing.assert_array_equal(size,counts)
    error = v.near(reference,features)
    def gap(a,b):
        return float(np.median(abs(features[a,:,2]-features[b,:,2])))
    return dict(feature_gap=error,queries=len(query),support=n,sparse=int((size<3).sum()),
                median_donors=float(np.median(size)),median_coupling=gap(4,2),
                median_reversal=gap(4,3),median_center_change=gap(4,0))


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
            counts[phase] = rebuild(history,query,grids,z['start'],z['features'],z['donors'])
            print('Reconstructed grids',site,phase,flush=True)
    with np.load(files[site+'.npz']) as a:
        act = a['activation']
    assert act.shape==(5,2,len(pred))
    anchor = pred[:,[labels.index('no_noise897'),labels.index('raw906')]].mean(1)
    corrected = anchor[:,None]+(act[:,0]-act[:,1]).T/2.
    v.near(corrected,pred[:,[329,330,331,332,663]])
    v.near(act[-1].T,pred[:,327:329])
    counts['held']['median_correction'] = float(np.median(abs(pred[:,-1]-anchor)))
    return counts


def replay(key,r,y,p,labels,scores,previous,shared):
    report = scores['panels'][key]
    with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
        saved = dict(f)
    names,members,roster = field(labels)
    assert len(names)==57952 and names==saved['names'].tolist()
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
    old_file = previous_check.OUT/'scores'/(key+'.npz')
    with np.load(v.checked(old_file,previous['files'][key+'.npz'])) as f:
        old_points = pd.Series(points,index=names).iloc[roster[1]]
        assert len(f['mae'])==len(old_points)==53302
        prior_gap = v.near(f['mae'],old_points.loc[f['names']])
    fixed = saved['winners'][0,[1,0]].tolist()+[names.index(k) for k in
        ('no_noise897+raw906','nci','recovery','susceptibility897','raw906','heterogeneity906','factors921','contextual933')]+[names.index(k) for k in labels[309:335]+GRID]
    keys = KEYS+['previous_winner','expanded_winner','anchor','nci','recovery','susceptibility897',
                 'raw906','heterogeneity906','factors921','contextual933']+labels[309:335]+GRID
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
    previous = json.loads(v.checked(previous_check.OUT/'scores/summary.json',SCORE).read_text())
    interactions = json.loads(v.checked(previous_check.OUT/'issued/issued.json',PARENT).read_text())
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
    assert issued['study']==scores['study']==951 and scores['issued']==issue_pin
    assert issued['parent']==PARENT and scores['previous']==SCORE and previous['issued']==PARENT
    assert parent['parent']==parent_audit.PARENT and factor['parent']==factors.PARENT
    assert hist['parent']==prior.PARENT and start897['parent']==previous_audit.PARENT and latent['parent']==surface.PARENT and controls['parent']==context.PARENT and scores['outcomes']==v.PINS['nci_unmeasured_scored']
    v.checked(Path('scripts/systems_growth_geometry.py'),issued['code'])
    v.checked(Path('scripts/systems_growth_geometry_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_geometry_plan.md'),issued['plan'])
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
        for file in files+[verified[site+'.npz']]:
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
        validation[site] = support(site,verified,p,labels,hist)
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
              for k in ('all','anchor','center951','summary951','uncoupled951','reversed951','matched')}
    passed['attribution'] = all(passed[k] for k in ('anchor','center951','summary951','uncoupled951','reversed951','matched'))
    assert passed==scores['passed']
    record = dict(study=951,issued=issue_pin,scores=score_pin,passed=passed,panels=results,
                  shared=[names[i] for i in shared],support=validation,
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (OUT/'verification.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main(*sys.argv[1:])
