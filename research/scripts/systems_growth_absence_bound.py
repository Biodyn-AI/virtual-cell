"""1008. Triangle-inequality limit with historical point gaps and frozen movements."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scripts import systems_growth_recovery as base

OUT = base.ROOT/'analyses/2026-12-19-systems-growth-absence'
ISSUED = '87560e5d6fac7c8056eb5f246617d58dc1af303a76d9d595c4d6660b1631d3bb'
SCORES = '6718e0efbae76b5eebcbe687669d45baecefe5dc074bb68a09298602d8affc40'


def budgets(pair,start,forecasts):
    movements = abs(forecasts-start[:,None])
    result = pd.DataFrame(movements).groupby(np.asarray(pair)).mean().mean(0).to_numpy()
    keys,index,count = np.unique(pair,return_inverse=True,return_counts=True)
    manual = (1./(count[index]*len(keys)))@movements
    np.testing.assert_allclose(manual,result,atol=1.e-12,rtol=0.)
    return result


def checked(path,pin):
    assert base.digest(path)==pin
    return json.loads(path.read_text())


def run():
    assert __debug__
    parent = OUT.with_name('2026-12-19-systems-growth-signal')
    previous = checked(parent/'scores/summary.json',SCORES)
    current = checked(OUT/'issued/issued.json',ISSUED)
    chain = checked(parent/'issued/issued.json',current['parent'])
    assert current['parent']==previous['issued']
    root = OUT.with_name('2026-12-19-systems-growth-copula')/'issued'
    earlier = checked(root/'issued.json',chain['parent'])
    tables = {}
    for site in ('FF','FG'):
        name = site+'.npz'
        rows = base.roster(site,'held')
        for folder,ledger in [(root,earlier),(OUT/'issued',current)]:
            assert base.digest(folder/name)==ledger['files'][name]
        with np.load(root/name) as f,np.load(OUT/'issued'/name) as z:
            for packet in [f,z]:
                np.testing.assert_array_equal(rows.center,packet['ids'])
            assert f['names'][-1]=='copula998' and z['names'][-1]=='absence1008'
            a,b,proxy,keep = f['values'][:,-1],z['challenger'],z['proxy'],z['supported']
            good = keep&((b-a)*(b-proxy)>0.)
            positions = np.c_[z['values'][:,-1],np.where(good,b,a),np.where(keep,b,a)]
        single = rows.groupby('pair').line.transform('nunique').to_numpy()==1
        for key in ('date','experiment','single','multiple'):
            include = {'single':single,'multiple':~single}.get(key,np.ones(len(a),bool))
            panel = site+'_'+key
            q = previous['panels'][panel]
            assert q['wells']==int(include.sum()) and q['pairs']==rows.pair[include].nunique()
            rival = min(q['mae'],q['groups']['all']['mae'])
            gap = q['groups']['copula998']['mae']-rival
            change = budgets(rows.pair[include],a[include],positions[include])
            assert (np.diff(change)>=-1.e-10).all()
            tables[panel] = dict(gap=gap,prior=rival,maximum_possible_improvement=change.tolist(),
                                 upper_limit_vs_prior=(change-gap).tolist())
    file = OUT/'bound.json'
    with file.open('x') as out:
        json.dump(dict(study=1008,issue=ISSUED,prior=SCORES,code=base.digest(Path(__file__)),
                       order=['issued','guarded','supported'],panels=tables),out,indent=2,allow_nan=False)
        out.write('\n')
    print(hashlib.sha256(file.read_bytes()).hexdigest())


if __name__=='__main__':
    run()
