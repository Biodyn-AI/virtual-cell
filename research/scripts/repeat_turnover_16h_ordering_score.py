"""Score source-only protein retention ranks on the previously enrolled Boston and Colorado proteins."""
import inspect
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_16h_atlas115_receivers import verify_issue
from repeat_turnover_16h_atlas115_scores import replicates
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def correlations(y,pred):
    a=rankdata(y)-.5*(len(y)+1);b=rankdata(pred,axis=0)-.5*(len(y)+1)
    den=np.sqrt((a@a)*np.einsum('ij,ij->j',b,b))
    return np.divide(a@b,den,out=np.zeros(len(den)),where=den>0)


def rank_review(cultures,pred,names,draws):
    def observed(columns):
        sub=cultures[:,columns];valid=np.isfinite(sub).any(1)
        return np.nanmedian(sub[valid],axis=1),pred[valid]
    n=cultures.shape[1];y,base=observed(np.arange(n))
    if len(y)<2 or np.ptp(y)==0:return dict(observed=len(y),enrolled=len(cultures))
    usable=np.ptp(base,axis=0)>0
    rho=correlations(y,base);score={k:(float(v) if ok else None) for k,v,ok in zip(names,rho,usable)}
    best=max((k for k in names[1:] if score[k] is not None),key=score.get)
    paired=rho[0]-max(v for k,v in score.items() if k!=names[0] and v is not None)
    diagnostics={}
    for j in range(n):
        yt,pt=observed([j])
        vals=correlations(yt,pt) if len(yt)>1 else []
        diagnostics[str(j)]=dict(genes=len(yt),spearman={k:(float(v) if np.ptp(pt[:,i]) and np.ptp(yt) else None)
                    for i,(k,v) in enumerate(zip(names,vals))})
    report=dict(observed=len(y),enrolled=len(cultures),scores=score,nominee=names[0],strongest=best,gain=float(paired),by_culture=diagnostics)
    if draws:
        rng=np.random.default_rng(116);uncertainty={}
        for mode in ('gene','gene_and_culture'):
            cases=replicates(n) if mode=='gene_and_culture' else {(1,)*n:1}
            expected=draws*np.array(list(cases.values()))/sum(cases.values());count=np.floor(expected).astype(int)
            count[np.argsort(-(expected-count),kind='stable')[:draws-sum(count)]]+=1
            g=[]
            for mult,size in zip(cases,count):
                yy,pp=observed(np.repeat(np.arange(n),mult))
                if len(yy)<2:continue
                for _ in range(size):
                    rows=rng.integers(len(yy),size=len(yy));vals=correlations(yy[rows],pp[rows])
                    # A flat competitor has no defined correlation. Exclude it
                    # from ordinary comparisons and define an all-tied draw conservatively.
                    valid=np.ptp(pp[rows],axis=0)>0
                    g.append(float(vals[0]-np.max(vals[1:][valid[1:]])) if np.ptp(yy[rows]) and valid[0] and valid[1:].any() else 0.)
            uncertainty[mode]=dict(draws=len(g),nonpositive=int(np.sum(np.asarray(g)<=0)),
                strongest_interval95=np.quantile(g,[.025,.975]).tolist() if g else None)
        report['uncertainty']=uncertainty
    return report


def run(studies,backup,repo):
    root,issue=verify_issue(studies,backup);area=root/'ordering';r=json.loads((area/'verified.json').read_text())
    from create_recovery import signer_fingerprint,verify_signed_receipt
    snap=Path(r['snapshot']);verify_signed_receipt(snap,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    read=checked(snap/'data/release.sha256',r['release']);dig={s[66:]:s[:64] for s in read.read_text().splitlines()}
    with np.load(checked(snap/'data/future.npz',dig['future.npz'])) as b:
        ids=b['ids'][b['primary']];values=b['values'][b['primary']];learned=b['names'].tolist()
    with np.load(root/'primary.npz') as b:
        np.testing.assert_equal(b['ids'],ids);prior=b['names'].tolist();base=b['values']
    names=['ordering/'+k for k in learned]+['primary/'+k for k in prior];pred=np.column_stack([values,base])
    impl='import json,sys,io\nfrom itertools import product\nfrom collections import Counter\nimport numpy as np\nfrom scipy.stats import rankdata\n'
    impl+='\n'.join(inspect.getsource(f) for f in (replicates,correlations,rank_review))
    impl+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:answer=rank_review(b['y'],b['p'],b['names'].tolist(),int(b['draws']))
print(json.dumps(answer,allow_nan=False))
"""
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py';matrices={};scores={}
    primary=json.loads((root/'results.json').read_text())['panels']
    for site in ('boston','colorado'):
        p=root/'outcomes'/(site+'.npz');rr=json.loads(p.with_suffix('.json').read_text());checked(p,rr['outcome'])
        with np.load(p) as b:
            pos={v:i for i,v in enumerate(b['ids'])};matrices[site]=b['old_fraction'][[pos[g] for g in ids]]
        payload=stream_packet(y=matrices[site],p=pred,names=np.array(names),draws=0)
        scores[site]=json.loads(remote(adapter,impl,'ranks',payload))
        # Confirm every previously released rank association, not just the winner.
        for k in prior:
            metrics=primary['primary/'+site+'/native'].get('score',{}).get(k)
            if metrics and metrics['spearman'] is not None:
                np.testing.assert_allclose(scores[site]['scores']['primary/'+k],metrics['spearman'],atol=2e-14)
    if all(v.get('gain',-1)>0 for v in scores.values()):
        for site,m in matrices.items():
            payload=stream_packet(y=m,p=pred,names=np.array(names),draws=4096)
            scores[site]=json.loads(remote(adapter,impl,'uncertainty',payload))
    dest=area/'results.json';save_json(dest,dict(secondary=True,historical_selection=r['release'],root_issue=issue['release'],sites=scores))
    save_json(repo/'results/repeat_turnover_16h_ordering_external.json',dict(secondary=True,full=digest(dest),sites=scores))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:4]))
