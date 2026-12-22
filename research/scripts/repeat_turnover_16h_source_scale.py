"""Historical cross-laboratory scale calibration using matched source proteins only."""
from hashlib import sha256
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
import warnings

import numpy as np
from scipy.stats import spearmanr
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_16h_atlas115 import estimate_rates
from repeat_turnover_16h_atlas115_scores import replicates,observed_errors,bootstrap
from repeat_turnover_16h_atlas115_source import GROWING
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_npz,save_json


def pairwise_anchor(axis,observations):
    m=len(axis[0]);design=np.vstack([*axis,np.ones(m)])
    if np.linalg.matrix_rank(design)!=m:raise ValueError('Historical lab graph is disconnected')
    values=np.linalg.lstsq(design,np.r_[observations,0.],rcond=None)[0]
    return values-np.median(values)


def scale_adjusted(fractions):
    rates=-np.log(np.clip(fractions,1e-5,1.))/16
    edges=[];log_ratios=[];shared=[]
    for a in range(rates.shape[1]):
        for b in range(a+1,rates.shape[1]):
            seen=np.isfinite(rates[:,a]+rates[:,b])
            if seen.sum()<10:continue
            av,bv=rates[seen,a],rates[seen,b]
            ar=np.diff(np.quantile(av,[.1,.9]))[0];br=np.diff(np.quantile(bv,[.1,.9]))[0]
            if min(ar,br)<=0:continue
            edge=np.zeros(rates.shape[1]);edge[a]=1;edge[b]=-1
            edges.append(edge);log_ratios.append(np.log(ar/br));shared.append((a,b,av,bv))
    if not edges:raise ValueError('No matched donor pair with variable rates')
    factor=np.exp(pairwise_anchor(edges,log_ratios))
    offset=pairwise_anchor(edges,[np.median(av/factor[a]-bv/factor[b]) for a,b,av,bv in shared])
    aligned=rates/factor-offset
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');gene=np.nanmedian(aligned,axis=1)
    center=np.nanmedian(gene);n=np.isfinite(aligned).sum(1);gene=np.where(np.isfinite(gene),gene,center)
    unshrunk=np.exp(-16*np.maximum(gene,0))
    shrunk=np.exp(-16*np.maximum(center+n/(n+2)*(gene-center),0))
    return {'scale_nominee':shrunk,'scale_unshrunk':unshrunk},dict(scale=factor.tolist(),offset=offset.tolist(),
        pairs=[dict(left=a,right=b,shared=len(av)) for a,b,av,bv in shared],center=float(center))


def forecast(raw,linear):
    new,info=scale_adjusted(raw);base,_=estimate_rates(raw)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for s,v in [('growing_mean',np.nanmean(raw,axis=1)),('growing_median',np.nanmedian(raw,axis=1)),
                ('source_geometric_fraction',np.exp(np.nanmean(np.log(np.clip(raw,1e-5,1)),axis=1))),
                ('linear_clock_median',np.nanmedian(linear,axis=1))]:
            base[s]=np.where(np.isfinite(v),v,base['no_gene_term'])
    return {**new,**base},info


def diagnostic(raw,linear,exact):
    out={};pred,info=forecast(raw,linear)
    for j in range(raw.shape[1]):
        remain=np.arange(raw.shape[1])!=j;past=raw[:,remain];held=raw[:,j]
        methods,context=forecast(past,linear[:,remain])
        table=np.column_stack(list(methods.values()));names=list(methods)
        tests={'all':np.isfinite(held)&np.isfinite(past).any(1)}
        if j==1:
            tests['native16']=tests['all']&np.isfinite(exact)
            tests['proxy16']=tests['all']&~np.isfinite(exact)
        for group,mask in tests.items():
            label=str(j)+'/'+group;n=int(mask.sum())
            if not n:out[label]={'genes':n};continue
            y=held[mask];p=table[mask];errors=np.abs(y[:,None]-p);metrics={}
            for i,k in enumerate(names):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore');rho=float(spearmanr(p[:,i],y).statistic) if n>=2 else float('nan')
                metrics[k]=dict(mean_absolute=float(errors[:,i].mean()),median_absolute=float(np.median(errors[:,i])),
                        signed=float(np.mean(p[:,i]-y)),spearman=rho if np.isfinite(rho) else None)
            basic=[0,*[i for i in range(1,len(names)) if names[i]!='scale_unshrunk']]
            uncertainty=bootstrap(y[:,None],p[:,basic],4096,('conditional',),115)['conditional']
            best=names[basic[1+int(np.argmin(errors.mean(0)[basic[1:]]))]]
            # Use a held laboratory's own location/range strictly as an oracle
            # diagnostic of estimation error, outside all ranked forecasts.
            native_rate=-np.log(np.clip(y,1e-5,1.))/16;pred_rate=-np.log(np.clip(p[:,0],1e-5,1.))/16
            target_span=np.diff(np.quantile(native_rate,[.1,.9]))[0];model_span=np.diff(np.quantile(pred_rate,[.1,.9]))[0]
            shift=np.median(native_rate-pred_rate)
            aligned=np.exp(-16*np.maximum(0,pred_rate+shift));oracle=None
            if model_span>0:
                scale=target_span/model_span;orr=np.exp(-16*np.maximum(0,scale*pred_rate+np.median(native_rate-scale*pred_rate)))
                oracle=float(np.mean(abs(orr-y)))
            old=basic.index(names.index('nominee'))-1
            out[label]=dict(genes=n,metrics=metrics,context=context,strongest=best,
                gain=float(metrics[best]['mean_absolute']-metrics['scale_nominee']['mean_absolute']),
                strongest_interval95=uncertainty['strongest_interval95'],nominee_gain_interval95=uncertainty['gain_interval95'][old],
                target_location_oracle_mae=float(np.mean(abs(aligned-y))),target_location_scale_oracle_mae=oracle,
                target_rate_p10_p90_span=float(target_span),predicted_rate_p10_p90_span=float(model_span))
    return pred,info,out


def run(studies,backup,repo):
    root=studies/'2026-12-08-repeat-protein-16h-transfer';area=root/'source_scale';area.mkdir(exist_ok=True)
    spec=repo/'docs/repeat_turnover_16h_source_scale_development.md';atlas=json.loads((root/'atlas.json').read_text())
    payload_path=checked(root/'atlas.npz',atlas['project'])
    with np.load(payload_path) as b:
        if b['labs'][:len(GROWING)].tolist()!=list(GROWING) or GROWING[1]!='munich':raise ValueError('Unexpected growing culture donors')
        ids=b['ids'];pr=b['primary'];payload=stream_packet(raw=b['geometric'][:,:4],linear=b['linear'][:,:4],exact=b['munich_measured'])
    impl='import json,io,sys,warnings\nfrom itertools import product\nfrom collections import Counter\nimport numpy as np\nfrom scipy.stats import spearmanr\n'
    impl+='\n'.join(inspect.getsource(f) for f in (replicates,observed_errors,bootstrap,estimate_rates,pairwise_anchor,scale_adjusted,forecast,diagnostic))
    impl+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
 p,info,scores=diagnostic(b['raw'],b['linear'],b['exact'])
out=io.BytesIO();np.savez_compressed(out,names=np.array(list(p)),values=np.column_stack(list(p.values())),
    details=np.array(json.dumps(dict(context=info,history=scores),allow_nan=False)));sys.stdout.buffer.write(out.getvalue())
"""
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    raw=remote(adapter,impl,'historical_scale',payload)
    with np.load(io.BytesIO(raw)) as out:
        names=out['names'];values=out['values'];report=json.loads(str(out['details']))
    if (root/'outcomes').exists():raise ValueError('Prospective supplemental issue requires still-masked receiving panels')
    with np.load(root/'conventional.npz') as b:
        np.testing.assert_equal(b['ids'],ids)
        for j,k in enumerate(names):
            if k in b['names']:np.testing.assert_allclose(values[:,j],b['values'][:,b['names'].tolist().index(k)],rtol=0,atol=1e-12)
    dest=area/'field.npz';save_npz(dest,dict(ids=ids,primary=pr,names=names,values=values))
    save_json(area/'historical.json',dict(**report,sites=list(GROWING),atlas=atlas['project'],output=digest(dest),registration=digest(spec),
        code=digest(Path(__file__)),remote_source=sha256(impl.encode()).hexdigest(),receiving_outcomes=0))
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy,signer_fingerprint,verify_signed_receipt
    from preserve_published_manifest import preserve
    files=[dest,area/'historical.json',payload_path,root/'atlas.json',root/'conventional.npz',root/'conventional.json',
        spec,Path(__file__),repo/'tests/test_repeat_turnover_16h_source_scale.py',repo/'scripts/repeat_turnover_16h_atlas115.py',
        repo/'scripts/repeat_turnover_16h_atlas115_scores.py']
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        stage=Path(tmp);hashes={}
        for p in files:clone_or_copy(p,stage/p.name);hashes[p.name]=digest(p)
        inventory=stage/'release.sha256';inventory.write_text(''.join(f'{v}  {k}\n' for k,v in sorted(hashes.items())))
        h=digest(inventory);snap=backup/'published_release_copies'/('protein_16h_source_scale_'+h[:12])
        preserve(stage,snap,h,len(hashes),backup,inventory.name)
    verify_signed_receipt(snap,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    for k,v in hashes.items():checked(snap/'data'/k,v)
    save_json(area/'verified.json',dict(release=h,snapshot=str(snap),files=len(files),receiving_outcomes=0))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:4]))
