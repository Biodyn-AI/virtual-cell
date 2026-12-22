"""Estimate protein stability order and compare rank-trained controls in held historical laboratories."""
from hashlib import sha256
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
import warnings

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata,spearmanr
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_16h_atlas115 import estimate_rates
from repeat_turnover_16h_atlas115_source import GROWING
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_npz,save_json


def normal_scores(values):
    return ndtri((rankdata(values)-.5)/len(values))


def consensus(raw,iterations,pseudo):
    counts=np.isfinite(raw).sum(1);total=np.zeros(len(raw))
    source=[]
    for column in raw.T:
        mask=np.isfinite(column)
        if not mask.any():continue
        pos=np.flatnonzero(mask);r=rankdata(column[pos])-1
        source.append((pos,r))
        total[pos]+=ndtri((r+.5)/len(r))
    output=total/np.maximum(counts+pseudo,1)
    for _ in range(iterations):
        center=np.zeros(len(raw));observed=counts>0;center[observed]=normal_scores(output[observed])
        total=np.zeros(len(raw))
        for pos,r in source:
            total[pos]+=np.interp(r,np.arange(len(r)),np.sort(center[pos]))
        output=total/np.maximum(counts+pseudo,1)
    return output


def models(raw,linear,arrested,visible):
    active=raw[:,visible];core,_=estimate_rates(active);first=consensus(active,4,1)
    bank={'rank_consensus':first,'no_alignment':consensus(active,0,1),'no_rank_shrinkage':consensus(active,4,0),
          'borda':consensus(active,0,0),**core}
    def fallback(v):return np.where(np.isfinite(v),v,core['no_gene_term'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');bank['frac_mean']=fallback(np.nanmean(active,axis=1));bank['frac_median']=fallback(np.nanmedian(active,axis=1))
        bank['linear_median']=fallback(np.nanmedian(linear[:,visible],axis=1))
    bank['arrested_rate']=fallback(np.exp(-16*arrested))
    # Preserve the non-growing historical sources for all competitors. A held
    # growing laboratory is removed from every input including its missingness.
    history=raw.copy();interpolated=linear.copy()
    hidden=sorted(set(range(4))-set(visible));history[:,hidden]=np.nan;interpolated[:,hidden]=np.nan
    for j,c in enumerate(history.T):bank['source_'+str(j)]=fallback(c)
    raw_features=np.c_[history,interpolated,arrested];valid=np.isfinite(raw_features)
    x=np.c_[np.column_stack(list(bank.values())),np.where(valid,raw_features,0),valid.astype(float)]
    return bank,x


def learners(parts,target,rank,q):
    from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression,Ridge
    from sklearn.preprocessing import StandardScaler
    x=np.concatenate(parts);targets=np.concatenate(target);ranked=np.concatenate(rank)
    # Equal weight for each historical source despite different protein coverage.
    weights=np.concatenate([np.repeat(len(x)/(len(parts)*len(v)),len(v)) for v in parts])
    scale=StandardScaler().fit(x,sample_weight=weights);x0=scale.transform(x);q0=scale.transform(q)
    out={}
    for role,labels in [('rank',ranked),('fraction',targets)]:
        for name,est in [('ridge',Ridge(alpha=25.)),('hist',HistGradientBoostingRegressor(max_iter=85,max_leaf_nodes=15,min_samples_leaf=15,
                l2_regularization=1.,random_state=115)),('forest',ExtraTreesRegressor(n_estimators=100,min_samples_leaf=6,max_features=.8,n_jobs=1,random_state=115))]:
            out[role+'/'+name]=est.fit(x0,labels,sample_weight=weights).predict(q0)
    rng=np.random.default_rng(115);pairs=[];labels=[]
    for part,v in zip(parts,target):
        rows=np.flatnonzero(np.isfinite(v));i,j=rng.choice(rows,size=(2,4096),replace=True);use=v[i]!=v[j]
        dx=(part[i[use]]-part[j[use]])/scale.scale_;wins=v[i[use]]>v[j[use]]
        pairs.extend([dx,-dx]);labels.extend([wins,~wins])
    ranker=LogisticRegression(C=.1,max_iter=600,fit_intercept=False).fit(np.concatenate(pairs),np.concatenate(labels))
    out['pairwise_logistic']=q0@ranker.coef_[0]
    return out


def rank_uncertainty(target,pred,draws,seed):
    # A multinomial gene resample permits reuse of each column's sorted order.
    # The midpoint of each tied group's empirical mass exactly recovers the
    # repeated-row Spearman ranks, including their common duplicate multiplicity.
    cols=np.c_[target,pred];groups=[]
    for c in cols.T:
        idx=np.argsort(c,kind='stable');v=c[idx];starts=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1]
        inv=np.empty(len(v),int);inv[idx]=np.cumsum(np.r_[True,v[1:]!=v[:-1]])-1
        groups.append((idx,starts,inv))
    rng=np.random.default_rng(seed);gain=[];n=len(target);probs=np.full(n,1./n)
    for k in range(0,draws,16):
        w=rng.multinomial(n,probs,size=min(16,draws-k));scores=[]
        for j,(idx,starts,inv) in enumerate(groups):
            mass=np.add.reduceat(w[:,idx],starts,axis=1)
            ranks=(np.cumsum(mass,axis=1)-.5*mass)[:,inv]-n/2
            ss=np.sqrt(np.sum(w*ranks**2,axis=1))
            if j==0:y=ranks;sy=ss;continue
            val=np.sum(w*ranks*y,axis=1);scores.append(np.divide(val,ss*sy,out=np.zeros_like(val),where=ss*sy>0))
        v=np.asarray(scores);gain.extend(v[0]-np.max(v[1:],axis=0))
    return dict(draws=draws,strongest_interval95=np.quantile(gain,[.025,.975]).tolist(),nonpositive=int(np.sum(np.asarray(gain)<=0)))


def experiment(raw,linear,arrested,exact,site):
    outer=[j for j in range(4) if j!=site];base,q=models(raw,linear,arrested,outer)
    parts=[];labels=[];ranks=[]
    for donor in outer:
        inner=[j for j in outer if j!=donor];_,x=models(raw,linear,arrested,inner)
        mask=np.isfinite(raw[:,donor])&np.isfinite(raw[:,inner]).any(1)
        y=raw[mask,donor];parts.append(x[mask]);labels.append(y);ranks.append((rankdata(y)-.5)/len(y))
    base.update(learners(parts,labels,ranks,q));pred=np.column_stack(list(base.values()))
    report={};names=list(base)
    if site>=0:
        eligible=np.isfinite(raw[:,site])&np.isfinite(raw[:,outer]).any(1)
        groups={'all':eligible}
        if site==1:groups.update(native16=eligible&np.isfinite(exact),proxy16=eligible&~np.isfinite(exact))
        for group,select in groups.items():
            n=int(select.sum());y=raw[select,site];p=pred[select];score={}
            for j,k in enumerate(names):
                score[k]=float(spearmanr(p[:,j],y).statistic) if n>1 and np.ptp(p[:,j]) and np.ptp(y) else None
            good=[j for j,k in enumerate(names) if score[k] is not None]
            if n<2 or 0 not in good or len(good)<2:report[group]=dict(genes=n,scores=score);continue
            best=max((names[j] for j in good if j),key=score.get)
            report[group]=dict(genes=n,scores=score,strongest=best,gain=score[names[0]]-score[best],
                uncertainty=rank_uncertainty(y,p[:,good],2048,115))
    return names,pred,report


def run(studies,backup,repo):
    root=studies/'2026-12-08-repeat-protein-16h-transfer';area=root/'ordering';area.mkdir(exist_ok=True)
    spec=repo/'docs/repeat_turnover_16h_ordering_development.md';atlas=json.loads((root/'atlas.json').read_text())
    path=checked(root/'atlas.npz',atlas['project'])
    with np.load(path) as b:cols=dict(raw=b['geometric'],linear=b['linear'],arrested=b['arrested_hourly'],exact=b['munich_measured']);ids=b['ids'];primary=b['primary']
    impl='import json,io,sys,warnings\nimport numpy as np\nfrom scipy.special import ndtri\nfrom scipy.stats import rankdata,spearmanr\n'
    impl+='\n'.join(inspect.getsource(f) for f in (estimate_rates,normal_scores,consensus,models,learners,rank_uncertainty,experiment))
    impl+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:names,pred,record=experiment(b['raw'],b['linear'],b['arrested'],b['exact'],int(b['site']))
out=io.BytesIO();np.savez_compressed(out,names=np.array(names),values=pred,record=np.array(json.dumps(record,allow_nan=False)));sys.stdout.buffer.write(out.getvalue())
"""
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    all_scopes={};banks={}
    # Freeze the prospective bank first; subsequent scores on source labs cannot change it.
    for site in (-1,0,1,2,3):
        group='future' if site<0 else GROWING[site];packet=area/(group+'.npz');side=packet.with_suffix('.json')
        if not side.is_file():
            if (root/'outcomes').exists():raise ValueError('Historical selection cannot follow release of target outcomes')
            answer=remote(adapter,impl,'ordering',stream_packet(**cols,site=site))
            with np.load(io.BytesIO(answer)) as b:
                save_npz(packet,dict(ids=ids,primary=primary,names=b['names'],values=b['values']));record=json.loads(str(b['record']))
            save_json(side,dict(scores=record,output=digest(packet),source=digest(path),implementation=sha256(impl.encode()).hexdigest(),
                registration=digest(spec),held_receiver_values=0))
        note=json.loads(side.read_text());checked(packet,note['output']);all_scopes[group]=note['scores'];banks[group]=note['output']
        print(group,flush=True)
    files=[*area.glob('*.npz'),*(area/(g+'.json') for g in banks),path,root/'atlas.json',spec,Path(__file__),repo/'tests/test_repeat_turnover_16h_ordering.py']
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy,signer_fingerprint,verify_signed_receipt
    from preserve_published_manifest import preserve
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        stage=Path(tmp);hashes={}
        for p in files:clone_or_copy(p,stage/p.name);hashes[p.name]=digest(p)
        inventory=stage/'release.sha256';inventory.write_text(''.join(f'{v}  {k}\n' for k,v in sorted(hashes.items())))
        h=digest(inventory);snap=backup/'published_release_copies'/('protein_16h_rank_'+h[:12]);preserve(stage,snap,h,len(hashes),backup,inventory.name)
    verify_signed_receipt(snap,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    for k,v in hashes.items():checked(snap/'data'/k,v)
    save_json(area/'verified.json',dict(release=h,snapshot=str(snap),banks=banks,receiver_outcomes=0))
    save_json(repo/'results/repeat_turnover_16h_ordering_development.json',dict(release=h,sites=all_scopes,classification='historical development'))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:4]))
