"""979. Standalone reconstruction using the authenticated exhaustive 974L review."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts import systems_growth_consensus_verify as earlier

v = earlier.v
OUT = earlier.OUT.with_name('2026-12-19-systems-growth-coverage')
ISSUED = 'ab178f7548f7f79f700df67eb903baef5ecf2ba7d058c6875e8e9eb7126694b4'
PRIOR = '777da14a9b87f089a78d2e1177e6608feefb6430c17e4ad4eeeb103dd597aee1'
NAMES = ['low979','high979','reverse979','linear979','smooth979','linked979',
         'uncorrected979','no_ordered979','coverage979']
KEYS = ['all','previous']+['974L_'+k for k in earlier.LINKED_KEYS]+['singles','controls','matched','new_matched']


def registry(labels):
    base,members,old = earlier.expanded(labels[:700])
    first = sorted(members[j][0] for j in old[-4])
    members += [(k,) for k in range(700,708)]
    for j in range(699,708):
        members.extend((i,j) for i in first)
        first.append(j)
    members.append((708,))
    names = ['+'.join(labels[i] for i in row) for row in members]
    def include(pool):
        return np.array([j for j,m in enumerate(members) if pool.issuperset(m)])
    singles = np.array([j for j,m in enumerate(members) if len(m)==1 and m[0] in set(first)])
    matched = {i for j in old[-2] for i in members[j]}|{699}
    controls = set(range(700,708))
    recent = controls-{labels.index('high979'),labels.index('no_ordered979')}
    return names,members,[np.arange(len(names)-1),np.arange(len(base)),*old,
            singles,include(controls),include(matched|recent),include(recent)]


def recover(pair,y,p,w,members,groups,prior,current,former):
    # Every old group's previously certified winner covers its minimum in
    # every draw. Re-evaluate the entire growth of the field and the union
    # of the old winning sets, including any numeric ties selected now.
    start = len(prior['mae'])
    active = np.unique(np.concatenate([prior['winners'].ravel(),current['winners'].ravel(),
                  [start-1],np.arange(start,len(members)),*groups[-4:]]))
    index = np.full(len(members),-1)
    index[active] = np.arange(len(active))
    selected = [index[g][index[g]>=0] for g in groups]
    points,best = earlier.context.prior.reselect(pair,y,p,w,[members[j] for j in active],
                                                selected,index[current['winners']])
    shift = w@(abs(y-p[:,former])-abs(y-p[:,-1]))
    count = prior['winners'].shape[1]
    v.near(prior['gains'][:,:count]+shift[:,None],best[:,2:2+count])
    v.near(np.minimum(prior['gains'][:,0],0.)+shift,best[:,1])
    v.near(points[active<start],prior['mae'][active[active<start]])
    return np.r_[prior['mae'],points[active>=start]],best


def reconstruct(site,rows,labels,p,filename):
    full = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl')).set_index('center')
    with np.load(v.original('nci_unmeasured_issued','held/'+site+'_inputs.npz')) as z:
        support = full.loc[z['training_ids']]
    query = full.loc[rows.center]
    assert query.response.isna().all() and not support.newplate.any()
    def key(r):
        doses = (r.dose_a,r.dose_b)
        return r.pair,doses if str(r.first)<=str(r.second) else doses[::-1]
    seen = {}
    for r in support.itertuples():
        seen.setdefault(key(r),set()).add(r.line)
    n = np.asarray([len(seen.get(key(r),())) for r in query.itertuples()])
    total = len(set(support.line))
    def take(name):
        return p[:,labels.index(name)]
    base = .5*take('curve_tree')+.25*(take('analog_tree')+take('base_ensemble'))
    v.near(base,take('anchor'))
    geo = take('geometry951')+.5*(take('disconnected')-take('communicating'))
    ordered = take('old231.dose_ordered')
    high_start = .5*(take('pair891')+take('pool933'))
    low_start = .5*(ordered+geo)
    def branches(folder,suffix):
        with np.load(folder/'issued'/(site+'.npz')) as z:
            anchor = z['anchor']
        # Reconstruct the stored movements without using the fitted coefficients.
        low = (geo+low_start+take('no_experts974'+suffix)-anchor)/2
        high = (take('grid974'+suffix)+high_start+take('no_context974'+suffix)-anchor)/2
        return low,high
    low,high = branches(earlier.OUT,'')
    low2,high2 = branches(earlier.OUT/'linked','L')
    predictions = []
    for i,k in enumerate(n):
        low_weight = min(1.,np.sqrt((total-k)/(total-1)))
        use = low_weight<=1/3
        a,b = low[i],high[i]
        predictions.append([a,b,a if use else b,(a*(total-k)+b*k)/total,
            low_weight*a+(1-low_weight)*b,high2[i] if use else low2[i],
            .5*(high_start[i]+take('grid974')[i]) if use else .5*(low_start[i]+geo[i]),
            b if use else a+(geo[i]-ordered[i])/4.,b if use else a])
    chosen = 9*(total-n)<=total-1
    with np.load(filename) as z:
        np.testing.assert_array_equal(rows.center,z['ids'])
        np.testing.assert_array_equal(n,z['donors'])
        assert total==int(z['total']) and z['names'].tolist()==NAMES
        record = dict(geometry_gap=v.near(geo,z['adjusted']),estimate_gap=v.near(predictions,z['values']),
                      lines=int(total),used_high=int(chosen.sum()))
        return np.column_stack([p,z['values']]),chosen,record,n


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
    for study in [974,968,956,951,946]:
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
    with np.load(v.checked(earlier.OUT/'linked/scores'/file,previous['files'][file])) as z:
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
    points,best = recover(frame.pair,y,p,w,members,groups,legacy,current,699)
    checked = recheck(frame,y,p,labels,current,legacy,scores['panels'][key],w,points,best,
                      bank,tags,third,coverage,shared)
    # Partition each registered difference without changing the pair weights.
    weights = w[0]
    prior_winner = members[current['winners'][0,1]]
    prior_loss = abs(y-p[:,prior_winner].mean(1))
    by_branch = []
    for select in (~chosen,chosen):
        mass = weights*select
        by_branch.append(dict(wells=int(select.sum()),pairs=int(frame.loc[select,'pair'].nunique()),
                              mass=float(mass.sum()),low=float(mass@abs(p[:,700]-y)),
                              high=float(mass@abs(p[:,701]-y)),prior=float(mass@prior_loss)))
    low,high = by_branch
    v.near(low['low']+high['high'],points[-1])
    v.near(low['prior']+high['prior'],points[current['winners'][0,1]])
    print('Replayed',key,checked['contrast_gap'],flush=True)
    return dict(**checked,branches=by_branch)


def main(issue_pin,score_pin):
    assert __debug__
    parent = earlier.OUT
    v.checked(parent/'SHA256SUMS','a1fa9dd1367a0940931e956bfc0d9c4b846b27923a99a2bc761266bbd80e0447')
    review = json.loads(v.checked(parent/'linked/verification.json',
          '4ba1242c4d9552e2c07294657dacc8fb5a444adeeb13c039c3915748a82b3eb3').read_text())
    assert review['scores']==PRIOR and review['issued']==ISSUED
    v.checked(Path(earlier.__file__),review['reviewer'])
    previous = json.loads(v.checked(parent/'linked/scores/summary.json',PRIOR).read_text())
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issuer = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    assert scores['study']==issuer['study']==979 and scores['issued']==issue_pin
    assert scores['previous']==PRIOR and issuer['parent']==ISSUED
    assert scores['outcomes']==v.PINS['nci_unmeasured_scored']
    assert issuer['history']==earlier.audit.audit.ARCHIVE and issuer['plan']==scores['plan']
    v.checked(Path('scripts/systems_growth_coverage.py'),issuer['code'])
    v.checked(Path('scripts/systems_growth_coverage_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_coverage_plan.md'),issuer['plan'])
    scores_by_site = []
    for site in ('FF','FG'):
        file = site+'_date.npz'
        with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
            scores_by_site.append(z['mae'])
    shared = v.common_points(*scores_by_site,*(min(x[:70822]) for x in scores_by_site))
    print('Joint point improvements',len(shared),flush=True)
    record = dict(study=979,issued=issue_pin,scores=score_pin,panels={},forecasts={},
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    packets = []
    pin = ISSUED
    for folder in [parent/'linked/issued',parent/'issued',earlier.audit.OUT/'issued']:
        issued = json.loads(v.checked(folder/'issued.json',pin).read_text())
        packets.append({k:v.checked(folder/k,h) for k,h in issued['files'].items()})
        pin = issued['parent']
    assert pin==earlier.audit.PARENT
    older = earlier.audit.chain(pin)
    for site in ('FG','FF'):
        file = site+'.npz'
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        labels,p = earlier.audit.estimates(site,rows,older,packets[2])
        for files in [packets[1],packets[0]]:
            with np.load(files[file]) as z:
                np.testing.assert_array_equal(rows.center,z['ids'])
                p = np.column_stack([p,z['values']])
                labels.extend(z['names'].tolist())
        current = v.checked(OUT/'issued'/file,issuer['files'][file])
        p,chosen,check,n = reconstruct(site,rows,labels,p,current)
        assert all(check[k]==n for k,n in issuer['counts'][site].items())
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
    terms = ['matched',*NAMES[:-1]]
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
