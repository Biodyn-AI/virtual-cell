"""935. Historical calibration and rank-error diagnostics for fixed CD4 forecasts."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata

from scripts import five_expected_rank_run as bank
from scripts.systems_protein_cd8_inputs import SITES, check, checked, read, sha, write, manifest, cohort

PLAN = '49a6bb6239c0397029444929bf4a5fd1ee1be6851733a63e338b1daabd962359'
BEFORE = '8bef2cad22339aa68120dc726fd6b4a82a65cb61ce5e625dc1155cd651ea908d'
ISSUED = '56077c07d697652c3c2ba812ddf130689a3e97374108c9e51e09916ee11344bd'
REVIEW = 'e4efc5568d58daefbd202a18e9b99ef20e0783cb1dc0080cb57e7700970800b9'
MODES = ['unadjusted','laboratory','positive','unaugmented','displaced','full']
RIVALS = MODES[:-1]+['person_freq','lab_freq','person_target','lab_target','old926']
COMPONENTS = ['brier','rate','centered','detection','order','cross','rank']


def breakdown(y,p,pred):
    check(y.shape==p.shape==pred.shape and y.min()>=0 and np.isfinite(pred).all() and
          p.min()>=-2e-15 and p.max()<=1.+2e-15,'Invalid rank or detection probability')
    positive = y>0
    diff = p-positive
    centered = diff-diff.mean()
    order = np.zeros(len(y))
    if positive.any():
        order[positive] = (rankdata(y[positive])-.5-positive.sum()/2)/len(y)
    order = pred-.5-.5*(p-p.mean())-order
    brier = np.mean(diff**2)
    raw = np.mean((pred-(rankdata(y)-.5)/len(y))**2)
    items = dict(brier=brier,rate=diff.mean()**2,centered=np.mean(centered**2),
                 detection=.25*np.mean(centered**2),order=np.mean(order**2),
                 cross=np.mean(centered*order),rank=raw)
    np.testing.assert_allclose([items['rate']+items['centered'],sum(items[k] for k in COMPONENTS[3:6])],
                               [brier,raw],atol=2.e-15,rtol=0.)
    return items


def stats(records,index,comparisons,sizes=(16384,65536)):
    keys = list(records[0])
    check(all(list(row)==keys for row in records),'Changed metric order')
    table = np.array([list(r.values()) for r in records])
    n = len(table)
    labels = keys+[name+'_pct' for name in comparisons]
    def expand(means):
        values = [means]
        for a,b in comparisons.values():
            num,den = means[:,keys.index(a)],means[:,keys.index(b)]
            # Keep zero-denominator rows in every absolute statistic.
            values.append(np.divide(100*(den-num),den,out=np.full_like(den,np.nan),where=den>0))
        return np.column_stack(values)
    def row(scores):
        return {k:x if np.isfinite(x) else None for k,x in zip(labels,scores,strict=True)}
    means = row(expand(table.mean(0,keepdims=True))[0])
    omitted = [row(x) for x in expand((table.sum(0)-table)/(n-1))]
    limits,undefined = {},{}
    for size in sizes:
        counts = np.random.default_rng([866,index,size]).multinomial(n,[1/n]*n,size)
        draws = expand(counts@table/n)
        q = np.quantile(draws,[.025,.975,.0125,.9875,1/240,239/240],axis=0)
        limits[str(size)] = {k:dict(zip(['95','975','family'],r.reshape(3,2).tolist(),strict=True))
                             if np.isfinite(r).all() else None for k,r in zip(labels,q.T,strict=True)}
        undefined[str(size)] = {k:int(count) for k,count in zip(labels,np.isnan(draws).sum(0)) if count}
    return dict(mean=means,limits=limits,undefined=undefined,
                omissions={k:[item[k] for item in omitted] for k in labels})


def panel(root,site,index,keys,reader,old,issue):
    _,ref,q,_,ends,*_ = cohort(site)
    counts = (ref>0).sum(1)
    rates = np.column_stack([counts,(counts+.25*counts.mean()+.5)/161,
                             np.full(len(ref),(counts.sum()+.5)/(ref.size+1))])
    key = site+'.npz'
    with np.load(checked(root.parent/'2026-12-19-systems-cd4-marginal'/key,issue['files'][key])) as f:
        np.testing.assert_equal(f['ends'],ends)
        np.testing.assert_allclose(f['rates'],rates,atol=2.e-15,rtol=0.)
        check(f['names'].tolist()==['distribution930/'+str(k) for k in [5930,6930,7930,*MODES]],
              'Changed column order')
        terms = f['terms']
        np.testing.assert_equal(terms,f['individual'].mean(0))
        np.testing.assert_equal(terms[:,:,0],f['pred'][:,3:])
        np.testing.assert_allclose(terms[:,2,1],1.,atol=2.e-15,rtol=0.)
    with np.load(checked(root.parent/'2026-12-19-systems-cd4-detection'/key,old['files'][key])) as f:
        np.testing.assert_equal(f['ends'],ends)
        probability = f['params'][:,:,0].mean(0)
        raw = f['values'][:,2]
        baseline = {k:a for k,a in zip(f['metrics'].tolist(),f['participants'].T,strict=True)}
    records = []
    for i,(person,cells) in enumerate(zip(keys,q,strict=True)):
        sl = slice(0 if i==0 else ends[i-1],ends[i])
        actual = reader(site,person)
        np.testing.assert_array_equal(actual[:,1],cells[:,5])
        y = actual[:,0]
        rank,p,order = terms[sl].transpose(2,0,1)
        np.testing.assert_allclose(rank,.5+.5*(p-p.mean(0))+order,atol=2.e-14,rtol=0.)
        np.testing.assert_allclose(p[:,-1].mean(),rates[i,1],atol=2.e-14,rtol=0.)
        observed = (y>0).astype(float)
        row = dict(frequency=observed.mean(),cells=len(y),zeros=int((y==0).sum()))
        constants = [counts[i]/128,counts.mean()/128,*rates[i,1:]]
        for k,r in zip(RIVALS[5:9],constants,strict=True):
            row[k+'_brier'] = np.mean((r-observed)**2)
        for j,k in enumerate(MODES):
            value = np.ones(len(y)) if k=='positive' else p[:,j]
            row[k+'_brier'] = np.mean((value-observed)**2)
        for k,col,score in [('full',p[:,-1],rank[:,-1]),('unadjusted',p[:,0],rank[:,0]),
                            ('old926',probability[sl],raw[sl])]:
            components = breakdown(y,col,score)
            if k=='old926':
                for label in ('detection','order','cross','rank'):
                    expected = baseline['raw' if label=='rank' else label][i]
                    np.testing.assert_allclose(components[label],expected,atol=2.e-13,rtol=0.)
            row.update({k+'_'+label:value for label,value in components.items()})
        for rival in RIVALS:
            for label in (COMPONENTS if rival in ('old926','unadjusted') else ['brier']):
                row[rival+'_'+label+'_gain'] = row[rival+'_'+label]-row['full_'+label]
        records.append(row)
    path = root/key
    with path.open('xb') as f:
        np.savez(f,metrics=list(records[0]),participants=[list(r.values()) for r in records])
    ratios = {k+'_brier':['full_brier',k+'_brier'] for k in RIVALS}
    ratios.update({k+'_rank':['full_rank',k+'_rank'] for k in ('old926','unadjusted')})
    result = stats(records,index,ratios)
    result.update(people=len(q),queries=int(ends[-1]),zeros=sum(r['zeros'] for r in records))
    print(site,result['mean']['old926_brier_pct'],result['mean']['old926_rank_pct'],flush=True)
    return result,sha(path)


def run(root):
    checked(Path('docs/systems_cd4_probability_plan.md'),PLAN)
    early = read(root.parent/'2026-12-19-systems-cd4-detection/diagnosis.json',BEFORE)
    source = root.parent/'2026-12-19-systems-cd4-marginal'
    issue = read(source/'issued.json',ISSUED)
    verified = read(source/'review.json',REVIEW)
    check(early['study']==928 and issue['study']==930 and verified['issued']==ISSUED and
          issue['test']==SITES and issue['lock']==verified['lock'],'Invalid source')
    reader = bank.load_module(bank.BANK/'read_targets.py',bank.READER).read_targets
    sites,files = {},{}
    for index,(site,keys) in enumerate(manifest().items()):
        sites[site],files[site+'.npz'] = panel(root,site,index,keys,reader,early,issue)
    check(list(sites)==SITES and sum(x['people'] for x in sites.values())==140 and
          sum(x['queries'] for x in sites.values())==107323,'Incomplete coverage')
    report = dict(study=935,plan=PLAN,issued=ISSUED,previous=BEFORE,review930=REVIEW,
                  post_hoc=True,program=sha(Path(__file__)),files=files,sites=sites)
    print(write(root/'diagnosis.json',report),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
