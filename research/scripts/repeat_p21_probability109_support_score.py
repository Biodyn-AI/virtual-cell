"""Compare forecast errors by predeclared historical support, preserving all equal-input forecasts."""
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability109_originals import GROUPS
from repeat_p21_probability109_score import resample_losses,summarize
from repeat_p21_probability_review import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def review_support(q,target,last,scale,names,low,fixed):
    valid=np.isfinite(target);out={}
    levels=np.arange(1,10)/10
    for status,mask in [('high',~low),('low',low)]:
        k=mask&valid
        if not k.any():out[status]=dict(issued=int(mask.sum()),observed=0);continue
        y=(target[k]-last[k])/scale[k];d=y[:,None,None]-q[k]
        pin=(np.abs(d)/2+(levels-.5)*d).mean(2);selected=names.index('mixture');reference=names.index(fixed)
        check=summarize(target[k],last[k],scale[k],q[k],names,2048)
        gain=pin[:,reference]-pin[:,selected];rng=np.random.default_rng(109);bs=[]
        for _ in range(32):
            weights=rng.multinomial(len(y),np.full(len(y),1./len(y)),size=64)
            bs.extend((weights@gain/len(y)).tolist())
        out[status]=dict(issued=int(mask.sum()),observed=int(k.sum()),mixture=check['metrics']['mixture'],
            strongest_within=check['expanded'],strongest_overall=fixed,fixed_gain=float(gain.mean()),
            fixed_gain_cell95=np.quantile(bs,[.025,.975]).tolist(),whole_kinetics=check['ablations']['whole_kinetic_feature_removal'])
    return out


def run(studies,backup,repo):
    sys.path.insert(0,str(backup))
    from create_recovery import signer_fingerprint,verify_signed_receipt
    stage=studies/'2026-12-07-repeat-erk-akt-feasibility/p53/p21_probability109';area=stage/'support';pop=stage/'population'
    while not (pop/'results.json').is_file() or not (area/'verified.json').is_file():time.sleep(20)
    s=json.loads((area/'verified.json').read_text());source=Path(s['snapshot'])
    p=json.loads((pop/'verified.json').read_text());pr=Path(p['snapshot']);key=signer_fingerprint(backup/'signing/recovery_ed25519.pub')
    for folder in (source,pr):verify_signed_receipt(folder,key)
    meta=json.loads((source/'data/source.json').read_text())['groups']
    pre=json.loads(checked(pr/'data/banks/issued.json',p['issued']).read_text())['groups']
    registered=json.loads((stage/'results.json').read_text());all_scores=json.loads((pop/'results.json').read_text())['groups'];result={}
    worker='import numpy as np,json,sys,io\nLEVELS=np.arange(1,10)/10\nALPHA=.05/(109*110)\n'
    worker+='\n'.join(inspect.getsource(f) for f in (resample_losses,summarize,review_support))
    worker+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
 print(json.dumps(review_support(b['q'],b['target'],b['last'],b['scale'],b['names'].tolist(),b['low'],str(b['fixed'])),allow_nan=False))
"""
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    for g in GROUPS:
        with np.load(checked(source/'data'/(g+'.npz'),meta[g]['packet'])) as b:ids=b['ids'];low=b['low']
        with np.load(checked(pr/'data/banks'/(g+'.npz'),pre[g]['output'])) as b:
            np.testing.assert_equal(b['ids'],ids);popq=b['forecasts'];popnames=['population_'+v for v in b['names']]
        with np.load(checked(stage/'outcomes'/(g+'.npz'),registered['groups'][g]['full']['outcome'])) as b:
            np.testing.assert_equal(ids,b['ids']);target=b['target']
        lookup=dict(zip(ids,range(len(ids))));result[g]={}
        for c in ('full','matched'):
            issue=registered['groups'][g][c];label=g+'_'+c+'.npz';all_group=all_scores[g][c]
            with np.load(checked(stage/'issued'/label,issue['forecast'])) as b,np.load(checked(stage/'no_kinetic_features'/label,issue['control'])) as m:
                np.testing.assert_equal(b['ids'],m['ids']);rows=np.array([lookup[v] for v in b['ids']])
                q=(popq[rows]-b['last'][:,None,None])/b['scale'][:,None,None]
                q=np.concatenate([b['normalized'],m['normalized'][:,None,:],q],axis=1)
                names=b['names'].tolist()+['whole_kinetic_feature_removal']+popnames
                inputs=stream_packet(q=q,target=target[rows],last=b['last'],scale=b['scale'],names=np.array(names),
                    low=low[rows],fixed=all_group['expanded']['strongest'])
            detail=json.loads(remote(adapter,worker,'proper_scores',inputs));result[g][c]=detail
            n=sum(v['observed'] for v in detail.values())
            reconstructed=sum(v['observed']*v['mixture']['normalized_pinball'] for v in detail.values() if v['observed'])/n
            np.testing.assert_allclose(reconstructed,all_group['expanded']['candidate'],rtol=0,atol=1e-12)
    out=area/'results.json';save_json(out,dict(support=s['release'],primary=digest(stage/'results.json'),
        full_comparison=digest(pop/'results.json'),groups=result))
    save_json(repo/'results/repeat_p21_probability109_support_summary.json',dict(groups=result,results=digest(out)))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:4]))
