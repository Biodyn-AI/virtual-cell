"""Diagnose what historical mean p53 templates retain about the paired p21 response."""
import inspect
import io
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p21_probability109 import LEVELS,empirical_errors,lab_weights
from repeat_p21_probability109_issue import SOURCE,checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_p21_paired_radiation_model import p53_future,unit
from repeat_p53_feedback import scales
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

HORIZON=6


def paired_forcing(y,driver,w):
    mu=np.average(driver,axis=1,weights=w);center=driver-mu[:,None]
    ym=np.average(y,axis=1,weights=w);var=(center**2)@w
    slope=np.divide((y*center)@w,var,out=np.zeros(len(y)),where=var>1e-14)
    intercept=ym-mu*slope
    axis=np.maximum(0,(y*driver)@w/np.maximum(1e-14,(driver**2)@w))
    a=np.stack([intercept,np.maximum(0,ym),np.zeros(len(y))]);b=np.stack([slope,np.zeros(len(y)),axis])
    error=((y[None]-a[:,:,None]-b[:,:,None]*driver[None])**2)@w
    error[(a<0)|(b<0)]=np.inf;ix=error.argmin(0);cells=np.arange(len(y))
    return a[ix,cells],b[ix,cells]


def paired_forecast(signal,driver):
    width=scales(signal);z=(signal-signal.min(1)[:,None])/width[:,None]
    size=z.shape[1];t=np.arange(size+HORIZON);w=2.**(-(size-2-np.arange(size-1))/4)
    whole=np.column_stack([driver,p53_future(driver)])
    models=[];loss=[]
    for delay in (0,2):
        u=whole[:,np.maximum(0,t-delay)]
        for half in (2,6,16,48):
            r=2.**(-1/half);response=z[:,1:]-r*z[:,:-1]
            a,b=paired_forcing(response,u[:,:size-1],w)
            dev=response-a[:,None]-b[:,None]*u[:,:size-1]
            loss.append(np.average(np.abs(dev),axis=1,weights=w));v=z[:,-1].copy()
            for clock in range(size-1,size-1+HORIZON):v=r*v+a+b*u[:,clock]
            models.append(v-z[:,-1])
    errors=np.stack(loss);p=np.exp(-8*(errors-errors.min(0)))
    return (p*np.stack(models)).sum(0)/p.sum(0)


def diagnose(z,upstream):
    u=unit(upstream)
    rng=np.random.default_rng(109202612);perm=rng.permutation(len(u));shuffled=u[perm]
    template=np.median(u,axis=0);v=np.broadcast_to(template,u.shape);flat=np.zeros_like(u)
    original=paired_forecast(z,u)
    def energy(x):return np.mean((x-x.mean(1,keepdims=True))**2,axis=1)
    centered=u-u.mean(1,keepdims=True);c_template=template-template.mean()
    norms=np.sqrt((centered**2).sum(1)*(c_template**2).sum())
    corr=np.divide(centered@c_template,norms,out=np.full(len(z),np.nan),where=norms>1e-10)
    return dict(paired=original,shuffled=paired_forecast(z,shuffled),own_source_median=paired_forecast(z,v),
        flat=paired_forecast(z,flat),correlation=corr,individual_energy=energy(u),template_energy=energy(v),
        median_driver=template,permutation=perm)


def run(studies,repo):
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53';stage=root/'p21_probability109';diag=root/'p21_historical_driver_diagnosis'
    diag.mkdir(exist_ok=True);prior=root/'p21_paired_5gy';manifest=json.loads((prior/'issue_manifest.json').read_text())['files']
    conventional=json.loads((stage/'conventional.json').read_text());adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    source="import sys,io\nimport numpy as np\nHORIZON=6\n"
    source+='\n'.join(inspect.getsource(f) for f in (scales,unit,p53_future,paired_forcing,paired_forecast,diagnose))
    source+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:out=diagnose(b['z'],b['u']);out['ids']=b['ids']
s=io.BytesIO();np.savez_compressed(s,**out);sys.stdout.buffer.write(s.getvalue())
"""
    with np.load(checked(stage/'conventional/training.npz',conventional['training'])) as b:
        h=b['site']<2;ids=b['ids'][h];y=b['y'][h];site=b['site'][h];fold=b['fold'][h]
    groups={};methods={};packets={}
    for j,g in enumerate(SOURCE):
        src=checked(prior/(g+'_early.npz'),manifest[g+'_early.npz']);dest=diag/(g+'.npz');rows=site==j
        if not dest.exists():
            with np.load(src) as b:payload=stream_packet(z=b['early'],u=b['upstream'],ids=b['ids'])
            buf=remote(adapter,source,'issue',payload)
            with np.load(io.BytesIO(buf)) as reply:save_npz(dest,{k:reply[k] for k in reply.files})
        with np.load(dest) as b:
            np.testing.assert_equal(b['ids'],ids[rows]);perm=b['permutation']
            groups[g]=dict(source=digest(src),earlier_diagnosis=digest(dest),source_rows=int(rows.sum()),
              template_to_individual_temporal_energy=float(b['template_energy'].mean()/b['individual_energy'].mean()),
              median_time_correlation=float(np.nanmedian(b['correlation'])),identical_shuffled_driver_rows=int((perm==np.arange(len(perm))).sum()))
            for k in ('paired','shuffled','own_source_median','flat'):methods.setdefault(k,[]).append(b[k])
        p=checked(stage/'conventional'/(g+'.npz'),conventional['groups'][g]['output'])
        with np.load(p) as b:
            np.testing.assert_allclose(methods['flat'][-1],b['flat'],rtol=1e-10,atol=1e-10)
            methods.setdefault('two_source_median',[]).append(b['forced'])
            packets[g]=b['receiving_boost']
    losses={}
    for k,v in methods.items():
        prediction=np.concatenate(v);base=np.repeat(prediction[:,None],9,axis=1)
        calibrated=empirical_errors(base,y,site,fold)
        d=y[:,None]-calibrated
        losses[k]=np.maximum(d*LEVELS,d*(LEVELS-1)).mean(1)
    booster=np.concatenate([packets[g] for g in SOURCE]);d=y[:,None]-booster
    losses['receiving_boost']=np.maximum(d*LEVELS,d*(LEVELS-1)).mean(1)
    for j,g in enumerate(SOURCE):
        valid=(site==j)&np.isfinite(y);rng=np.random.default_rng(109);q=groups[g]
        q['observed']=int(valid.sum());q['cross_fitted_pinball']={k:float(v[valid].mean()) for k,v in losses.items()}
        compare={}
        for better,worse in [('paired','two_source_median'),('paired','shuffled'),('paired','flat'),('two_source_median','flat'),('paired','receiving_boost')]:
            diff=(losses[worse]-losses[better])[valid];reps=np.concatenate([diff[rng.integers(len(diff),size=(64,len(diff)))].mean(1) for _ in range(32)])
            compare[better+'_over_'+worse]=dict(gain=float(diff.mean()),cell_95=np.quantile(reps,[.025,.975]).tolist())
        q['comparisons']=compare
    save_json(diag/'source_diagnosis.json',dict(groups=groups,code=digest(Path(__file__)),historical_only=True,
        reviewed_annotations='Source-only comparison of earlier p53 supplied from the same nucleus, permuted between nuclei, or from the median. All models forecast six hours without later p53.',
        receiving_outcomes=0));return groups


if __name__=='__main__':print(json.dumps(run(*(Path(p).resolve() for p in sys.argv[1:3])),indent=2))
