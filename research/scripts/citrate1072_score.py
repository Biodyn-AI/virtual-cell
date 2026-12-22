"""Compare 1072 against the complete reciprocal transfer field."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

from scripts import citrate1072 as model
from scripts.systems_citrate_auxiliary_test import checked,record,extend,old
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES


def assess(site,d,y,bank):
    require(tuple(bank)==model.NAMES,'Wrong competitor list')
    n=len(np.unique(d))
    residual=np.stack(list(bank.values()),axis=1)-y[:,None,:]
    np.testing.assert_allclose(residual.sum(2),0.,rtol=0.,atol=1.e-10)
    terms,loss,group=extend(d,[],list(model.NAMES),residual)
    eligible=group['eligible']
    ix=[terms.index(name) for name in model.NAMES[:-1]]
    require(len(terms)==len(set(terms)) and terms[-1]==model.NAMES[-1],'Wrong field')
    single=old.average(d,np.maximum(0.,residual).sum(2))
    np.testing.assert_allclose(single,loss[:,ix+[-1]],rtol=0.,atol=1.e-10)
    points=[dict(site=site,method=name,loss=value,eligible=i<len(eligible))
            for i,(name,value) in enumerate(zip(terms,loss.mean(0),strict=True))]
    weights,freq=old.sampling.schedule(n)
    trial=weights@loss[:,-1]
    groups={'field':eligible,'expanded':np.arange(len(terms)-1),'singles':ix,
            'conventional':[terms.index(name) for name in model.old.CONVENTIONAL]}
    for label,keys in [('previous',model.previous.NAMES),('original1056',model.old.NAMES),('controls',model.CONTROLS)]:
        indices=[model.NAMES.index(k) for k in keys]
        subset,expected,_=extend(d,[],list(keys),residual[:,indices])
        groups[label]=[terms.index(k) for k in subset]
        np.testing.assert_allclose(loss[:,groups[label]],expected,atol=1.e-12,rtol=0.)
    groups.update({name:[terms.index(name)] for name in model.NAMES[:-1]})
    checks,drops=[],[]
    for key,indices in groups.items():
        subset=loss[:,indices]
        best=old.verified_minimum(subset,weights)
        winner=terms[indices[subset.mean(0).argmin()]]
        records,omissions=old.contrast(site,'TV',key,trial,best,n,freq,winner,len(indices))
        checks.extend(records)
        drops.extend(omissions)
    return points,checks,drops


def run(root,pin):
    torch.set_num_threads(1)
    issued=record(root/'issued.json',pin)
    require(__debug__ and issued['study']==1072 and issued['names']==list(model.NAMES)
            and issued['code']=={k:digest(REPO/k) for k in model.CODE}
            and issued['plan']==digest(REPO/model.PROTO)==model.PLAN,'Changed study')
    folder=root/'scores'
    folder.mkdir()
    points,checks,drops=[],[],[]
    for site in SITES:
        meta=issued['sites'][site]
        packet,y,rows=model.old.load(root,site)
        d=packet['d']
        require(meta['training']==list(model.old.sources(site)) and len(np.unique(d))==meta['people']
                and len(d)==meta['rows'],'Wrong split')
        with np.load(checked(root/(site+'_pred.npz'),meta['sha256'])) as f:
            np.testing.assert_equal(rows,f['rows'])
            bank=dict(zip(f['names'].tolist(),f['pred'],strict=True))
        a,b,c=assess(site,d,y,bank)
        points.extend(a)
        checks.extend(b)
        drops.extend(c)
        print(site,len(a),len(b),len(c),flush=True)
    decisions={key:old.decision(checks,[key]) for key in ('field','expanded','singles','conventional','previous','original1056','controls')}
    decisions['contribution']=old.decision(checks,list(model.CONTROLS))
    output=dict(study=1072,plan=model.PLAN,code=issued['code'],predictions=pin,decisions=decisions,
                comparisons=len(checks),omissions=len(drops),points=len(points))
    for label,rows in [('summary',checks),('omissions',drops),('points',points)]:
        output[label+'_sha256']=old.archive_csv(folder/(label+'.csv.gz'),rows)
    receipt=folder/'assessment.json'
    with receipt.open('x') as out:
        json.dump(output,out,indent=2,allow_nan=False)
    print(digest(receipt))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
