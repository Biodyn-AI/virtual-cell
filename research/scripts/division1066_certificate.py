"""Independently check the loss ceilings and tangent certificates in 1066."""
from collections import Counter
import itertools
import json
from pathlib import Path
import numpy as np
from scripts import division1066 as d
from scripts import systems_division_renewal as b

PIN = 'bf51448f01b5a3182cc678151b2537c12f8b276f0c57e2a81e550da4b0c794c6'


def support(p,y,w):
    """Tangent of one minus squared error evaluated at every simplex vertex."""
    error = (p@w-y)[:,None]
    return 1+error**2-2*error*(p-y[:,None])


def group_draws(n):
    if n==275:
        samples = np.random.default_rng(876).multinomial(n,np.full(n,1/n),size=16384)
        return samples/n,np.ones(len(samples),int)
    counts = Counter(tuple(sorted(row)) for row in itertools.product(range(n),repeat=n))
    patterns,mass = zip(*sorted(counts.items()))
    return np.array([np.bincount(row,minlength=n) for row in patterns])/n,np.array(mass)


def compare(ref,saved,loss,n,mass):
    change = ref-loss
    errors = [abs(saved['gain']-change[0]),abs(saved['brier']-ref[0]),
              abs(saved['pct']-100*change[0]/ref[0])]
    errors.extend(abs(np.array(saved['omission'])-[change[1:n+1].min(),change[1:n+1].max()]))
    chosen = ref[n+1:]
    assert saved['undefined']==int(mass[chosen<=0].sum())
    for tag in ('absolute','relative'):
        gain = change[n+1:]
        if tag=='relative':
            if np.any(chosen<=0):
                assert saved[tag] is None
                continue
            gain = 100*gain/chosen
        repeated = np.repeat(gain,mass)
        q = np.quantile(repeated,[.025,.975,.0125,.9875,.003125,.996875])
        actual = np.r_[saved[tag]['95'],saved[tag]['975'],saved[tag]['99375']]
        errors.extend(abs(q-actual))
    return max(errors)


def review(site,report,source):
    file = site+'_all.npz'
    archive = b.load(b.checked(d.s.OUT/file,source['files'][file]))
    samples = []
    for study,pin in d.ISSUED.items():
        note = json.loads(b.checked(Path(f'results/division{study}_issued.json'),pin).read_bytes())
        path = b.BASE/f'2026-12-21-division-{study}'/(site+'.npz')
        samples.append(b.load(b.checked(path,note['sites'][site]['file'])))
    sources = json.loads(b.previous('scored.json').read_text())['checks']['history_'+site]['sources']
    labels = '2026-12-14-division-live-history/'+site+'/later.npz'
    answers = b.load(b.checked(b.BASE/labels,sources[labels]))
    for sample in samples:
        for key in ('field','key'):
            np.testing.assert_equal(sample[key],answers[key])
    keys = np.concatenate([a['names'] for a in samples]).tolist()
    bank = np.hstack([a['pred'] for a in samples])
    target = (answers['lag']>0).astype(float)
    units = np.unique(answers['field'])
    np.testing.assert_equal(units,archive['units'])
    n = len(units)
    indices = [np.flatnonzero(answers['field']==v) for v in units]
    rate = np.empty_like(target)
    for ids in indices:
        hour = samples[-1]['hour'][ids]
        for now in np.unique(hour):
            use = ids[hour==now]
            rate[use] = target[use].mean()
    sampled,mass = group_draws(n)
    w = np.vstack([np.ones(n)/n,(1.-np.eye(n))/(n-1),sampled])
    full = np.minimum(archive['base_minima'],(archive['extras'].T@w.T).min(0))
    augmented = np.minimum(full,archive['candidate']@w.T)
    worst = 0.
    records,missed = {},{}
    for menu,items in report['menus'].items():
        names = items['names']
        assert names==([keys[8],keys[17],keys[26]] if menu=='nominees' else keys)
        p = bank[:,[keys.index(k) for k in names]]
        records[menu] = {}
        for stage in ('points','omissions','necessary','oracle'):
            item = items[stage]
            saved = item['panels'][site]
            if stage=='oracle':
                errors = (p-target[:,None])**2
                estimate = p[np.arange(len(p)),errors.argmin(1)]
            else:
                coef = np.array(item['weights'])
                assert min(coef)>=0 and abs(coef.sum()-1)<1.e-13
                estimate = p@coef
            own = np.array([np.mean((target[ix]-estimate[ix])**2) for ix in indices])
            random = (estimate-rate)**2+rate*(1-rate)
            chance = np.array([random[ix].mean() for ix in indices])@w.T
            loss = own@w.T
            worst = max(worst,abs(saved['error']-loss[0]))
            for ref,tag in [(full,'full'),(augmented,'including_nominee'),(chance,'assignment')]:
                worst = max(worst,compare(ref,saved[tag],loss,n,mass))
            if stage=='oracle':
                missed[menu] = dict(nonpositive=int(mass[loss[n+1:]>=full[n+1:]].sum()),
                                    draws=int(mass.sum()),other_omissions=int((loss[1:n+1]>=full[1:n+1]).sum()))
            elif site!='Clemson10':
                # Build tangent values directly from the individual prediction errors,
                # independently of the optimizer and its recording Gram matrices.
                tangent = support(p,target,coef)-1
                planes = np.array([tangent[ix].mean(0) for ix in indices])
                rows = [0]
                if stage!='points':
                    rows.extend(range(1,n+1))
                if stage=='necessary' and site=='Clemson20':
                    rows.extend((np.flatnonzero(mass>=147)+n+1).tolist())
                records[menu][stage] = (100*(1+(w[rows]@planes)/full[rows,None]),
                                        100*(1-loss[rows]/full[rows]))
    return records,missed,worst


def verify():
    report = json.loads(b.checked(Path('results/division1066.json'),PIN).read_bytes())
    source = json.loads(b.checked(Path('results/division1062_scores.json'),d.SCORES).read_bytes())
    assert report['scores']==d.SCORES and report['review']==d.REVIEW
    panels,failures,worst = {},{},0.
    for site in ('Clemson20','Granada','Clemson10'):
        panels[site],failures[site],gap = review(site,report,source)
        worst = max(worst,gap)
    proofs = {}
    for menu,rows in report['menus'].items():
        proofs[menu] = {}
        for stage in ('points','omissions','necessary'):
            a = panels['Clemson20'][menu][stage]
            bcase = panels['Granada'][menu][stage]
            def collect(i):
                return np.concatenate([a[i][:1],bcase[i][:1],a[i][1:7],bcase[i][1:],a[i][7:]])
            upper,lower = collect(0),collect(1)
            item = rows[stage]
            dual = np.array(item['multipliers'])
            assert min(dual)>=0 and abs(dual.sum()-1)<1.e-13
            best = float((dual@upper[item['support']]).max())
            actual = float(lower.min())
            worst = max(worst,abs(best-item['upper']),abs(actual-item['lower']))
            assert actual-1.e-8<=best<0 and best-actual<1.e-7
            proofs[menu][stage] = dict(upper=best,lower=actual,requirements=len(upper))
    assert worst<1.e-8
    certificate = dict(study=1066,analysis=PIN,proofs=proofs,oracle_failures=failures,discrepancy=worst)
    print(d.s.m.old.save(Path('results/division1066_certificate.json'),certificate))
    print(certificate)


if __name__=='__main__':
    verify()
