"""929. Diagnose stability of historical CD4 method selection across disjoint cells."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_cd4_hurdle_score as earlier
from scripts.systems_cd4_hurdle_score import inputs, prior, check


PLAN = 'a403bffd25d9efd8f83c05fd9e853ec7335c789bb0061a87f00157b8a51b0ca2'
SCORE = '89034fd0e57db24429f0f8c06652eab4cf7e24a7c72a2920421d2a7c4069c2f1'
NAMES = ['oracle','individual_oracle','personal128','lab128','personalHalf','labHalf']
PAIRED = [(2,3,'paired128'),(4,5,'pairedHalf')]


def pilot(count):
    n = len(count)
    return .5+(inputs.ranks(count)-.5)*n/(n-1)


def columns(pairs):
    i,j,a = map(np.array,zip(*pairs,strict=True))
    return i,j,a*a,(1-a)**2,2*a*(1-a)


def errors(pred,target,terms):
    # Reuse the cross-products for all three mixing proportions.
    residual = pred-target[:,None]
    gram = residual.T@residual/len(residual)
    i,j,a,b,c = terms
    return a*gram[i,i]+b*gram[j,j]+c*gram[i,j]


def choose(risk):
    return np.argmax(risk<=risk.min(axis=-1,keepdims=True)+1.e-13,axis=-1)


def split_scores(samples,index,terms,repeats=16):
    n = len(samples)
    shape = n,repeats,2,2,2
    choices = np.empty(shape,dtype=np.int32)
    loss = np.empty(shape)
    apparent = np.empty(shape)
    weights = np.empty((n,2))
    truth = [inputs.ranks(y) for _,y in samples]
    for rep in range(repeats):
        halves = []
        for j,(_,y) in enumerate(samples):
            check(len(y)>=256,'Too few queries for disjoint pilots')
            order = np.random.default_rng([929,index,j,rep]).permutation(len(y))
            halves.append(np.split(order,[len(y)//2]))
        for direction in (0,1):
            # Score against the full original ranks only on the opposite half.
            held = []
            for j,(p,y) in enumerate(samples):
                test = halves[j][1-direction]
                held.append(errors(p[test],truth[j][test],terms))
                weights[j,direction] = len(test)/len(y)
            for size,limit in enumerate([128,None]):
                rows = []
                for j,(p,y) in enumerate(samples):
                    select = halves[j][direction][:limit]
                    rows.append(errors(p[select],pilot(y[select]),terms))
                risk = np.stack(rows)
                selected = np.column_stack([choose(risk),np.full(n,choose(risk.mean(0)))])
                ix = np.s_[:,rep,direction,size,:]
                choices[ix] = selected
                apparent[ix] = np.take_along_axis(risk,selected,axis=1)
                loss[ix] = np.take_along_axis(np.stack(held),selected,axis=1)
    np.testing.assert_allclose(weights.sum(1),1.)
    return choices,loss,apparent,weights


def compare(bank,diagnostics,names,index,paired,sizes=(16384,65536)):
    n = len(bank)
    record = {key:dict(limits={},percent_limits={}) for key in names+[p[2] for p in paired]}
    def statistics(w):
        scores = w@diagnostics
        # The best fixed method must be found afresh in every bootstrap sample.
        best = np.concatenate([(part@bank).min(1) for part in np.array_split(w,1+len(w)//256)])
        for k,key in enumerate(names):
            yield key,scores[:,k],best
        for a,b,key in paired:
            yield key,scores[:,a],scores[:,b]
    weights = np.vstack([np.ones(n)/n,(1.-np.eye(n))/(n-1)])
    for key,loss,rival in statistics(weights):
        percent = 100*(rival-loss)/rival
        record[key].update(loss=loss[0],rival=rival[0],gain=rival[0]-loss[0],percent=percent[0],
                           omissions=percent[1:].tolist())
    for size in sizes:
        draws = np.random.default_rng([866,index,size]).multinomial(n,[1/n]*n,size)/n
        for key,loss,rival in statistics(draws):
            gain = rival-loss
            for field,values in [('limits',gain),('percent_limits',100*gain/rival)]:
                record[key][field][str(size)] = {label:np.quantile(values,[q,1-q]).tolist()
                                                for label,q in prior.LEVELS.items()}
    return record


def run(root):
    inputs.checked(root/'repo/docs/systems_cd4_selection_plan.md',PLAN)
    lock = earlier.model.program(root)
    folder = root.parent/'2026-12-19-systems-cd4-hurdle-score'
    with gzip.open(inputs.checked(folder/'scores/comparisons.json.gz',SCORE)) as f:
        doc = json.load(f)
    _,_,base,banks,signature = earlier.validate(folder,doc['pairs'])
    labels,pairs = prior.combinations(base+earlier.NAMES)
    check(doc['labels']==labels and doc['lock']==signature and len(labels)==40262,'Changed estimates')
    terms = columns(pairs)
    source = prior.prior
    read = source.load_module(source.BANK/'read_targets.py',source.READER).read_targets
    sites,files,training = {},{},{}
    for index,(site,meta) in enumerate(inputs.manifest().items()):
        forecasts,ends,query = banks[site]
        samples = []
        for key,p,x in zip(meta,np.split(forecasts,ends[:-1]),query,strict=True):
            actual = read(site,key)
            np.testing.assert_array_equal(x[:,5],actual[:,1])
            samples.append((p,actual[:,0]))
        bank = np.load(inputs.checked(folder/'scores'/(site+'.npy'),doc['files'][site]))
        rebuilt = np.stack([errors(p,inputs.ranks(y),terms) for p,y in samples])
        np.testing.assert_allclose(bank,rebuilt,rtol=0.,atol=2.e-13)
        choices,loss,apparent,weights = split_scores(samples,index,terms)
        # Each query gets the same weight within person, even for an odd number of rows.
        held = (loss.mean(1)*weights[:,:,None,None]).sum(1).reshape(len(bank),4)
        diag = np.column_stack([bank.min(1),bank[:,:len(doc['methods'])].min(1),held])
        training[site] = apparent.mean((0,1,2)).tolist()
        path = root/(site+'.npz')
        with path.open('xb') as f:
            np.savez(f,choices=choices,loss=loss,apparent=apparent,weights=weights,diagnostics=diag)
        files[path.name] = inputs.sha(path)
        sites[site] = compare(bank,diag,NAMES,index,PAIRED)
        print(site,[round(r['percent'],4) for r in sites[site].values()],flush=True)
    check(list(sites)==inputs.SITES and earlier.model.program(root)==lock,'Incomplete')
    report = dict(study=929,post_hoc=True,previous=SCORE,plan=PLAN,lock=lock,
                  files=files,sites=sites,pilot_mse=training,repeats=16)
    print(inputs.write(root/'diagnosis.json',report),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
