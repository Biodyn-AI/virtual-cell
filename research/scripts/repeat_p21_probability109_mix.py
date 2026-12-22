"""Fit once on two historical laboratories and issue the frozen equal-input comparison."""
import inspect
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize
from repeat_p21_probability109 import LEVELS,empirical_errors,lab_weights,weights
from repeat_p21_probability109_issue import SOURCE,checked,native_deciles,stream_packet
from repeat_p21_probability109_originals import GROUPS
from repeat_p21_probability_review import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def simple_quantiles(points):
    return np.repeat(points[:,None],len(LEVELS),axis=1)


def linear_meta(cube,y,site,train,query):
    """Fit signed linear coefficients and an intercept for each decile on source labels."""
    mass=lab_weights(site[train]);equal=np.full(cube.shape[1],1./cube.shape[1]);values=[];coefficients=[]
    for j,q in enumerate(LEVELS):
        design=cube[train,:,j];prior=np.r_[0.,equal]
        def objective(coef):
            residual=y[train]-coef[0]-design@coef[1:]
            # Huber smoothing only within 0.001 early range units gives a stable derivative.
            norm=np.hypot(residual,.001);loss=(q-.5)*residual+.5*norm
            derivative=mass*(.5-q-.5*residual/norm)
            penalty=coef-prior
            return mass@loss+.002*(penalty@penalty),np.r_[derivative.sum(),derivative@design]+.004*penalty
        fit=minimize(objective,prior,jac=True,method='L-BFGS-B',options=dict(maxiter=1200,ftol=1e-13,gtol=1e-7))
        if not fit.success:raise ValueError(f'Unable to fit linear meta-regression: {fit.message}')
        coefficients.append(fit.x.tolist())
        values.append(fit.x[0]+cube[query,:,j]@fit.x[1:])
    return np.sort(np.column_stack(values),axis=1),coefficients


def blend(scalar,quantiles,y,sites,fold,include_public):
    bank={};components={};details={}
    train=(sites<2)&np.isfinite(y);query=sites>=2
    for name,p in scalar.items():
        adjusted=empirical_errors(simple_quantiles(p),y,sites,fold)
        components[name]=adjusted
        bank[name+'_empirical']=adjusted[query]
        bank[name+'_centered']=(adjusted-adjusted[:,4,None]+p[:,None])[query]
    for name,raw in quantiles.items():
        arranged=np.sort(raw,axis=1)
        if name.startswith('chronos'):bank[name+'_native']=raw[query]
        bank[name+'_uncalibrated']=arranged[query]
        bank[name+'_historically_calibrated']=empirical_errors(arranged,y,sites,fold)[query]
        components[name]=arranged
    names=['forced','neighbors','historical_boost','receiving_boost']
    if include_public:names+=['chronos2','chronos3']
    def simplex(label,members,on):
        cube=np.stack([components[m] for m in members],axis=1)
        w=weights(cube[on],y[on],sites[on]);details[label]=dict(zip(members,w.tolist()))
        bank[label]=np.einsum('nmq,m->nq',cube[query],w)
    simplex('mixture',names,train)
    simplex('mixture_without_kinetics',names[1:],train)
    simplex('mixture_constant_forcing',['flat']+names[1:],train)
    simplex('mixture_source_harvard',names,train&(sites==0))
    simplex('mixture_source_darmstadt',names,train&(sites==1))
    cube=np.stack([components[m] for m in names],axis=1)
    bank['equal_weights']=cube[query].mean(axis=1)
    bank['median_blend']=np.median(cube[query],axis=1)
    bank['linear_meta'],details['linear_meta']=linear_meta(cube,y,sites,train,query)
    details['linear_order']=names
    return bank,details


def bounded_blend(adapter,scalar,quantiles,y,sites,fold,include_public):
    functions=(lab_weights,empirical_errors,weights,linear_meta,simple_quantiles,blend)
    source="import sys,io,json\nimport numpy as np\nfrom scipy.optimize import minimize\nLEVELS=np.arange(1,10)/10\n"
    source+='\n'.join(inspect.getsource(function) for function in functions)
    source+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
    points={k[2:]:b[k] for k in b.files if k.startswith('p_')}
    raw={k[2:]:b[k] for k in b.files if k.startswith('q_')}
    bank,details=blend(points,raw,b['y'],b['sites'],b['fold'],bool(b['include_public']))
stream=io.BytesIO()
np.savez_compressed(stream,**bank,_weights=json.dumps(details))
sys.stdout.buffer.write(stream.getvalue())
"""
    packet=stream_packet(**{'p_'+k:v for k,v in scalar.items()},**{'q_'+k:v for k,v in quantiles.items()},
                         y=y,sites=sites,fold=fold,include_public=include_public)
    archive=remote(adapter,source,'blend',packet)
    with np.load(io.BytesIO(archive)) as b:
        return {k:b[k] for k in b.files if k!='_weights'},json.loads(str(b['_weights']))


def run(studies,repo):
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53'
    stage=root/'p21_probability109';area=stage/'conventional';old=root/'p21_paired_5gy'
    plan=repo/'docs/repeat_p21_probability109_plan.md';conv=json.loads((stage/'conventional.json').read_text())
    checked(plan,conv['registration'])
    earlier=json.loads((stage/'public_inputs.json').read_text())
    historical=json.loads((old/'issue_manifest.json').read_text())['files']
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    proof={};groups=SOURCE+GROUPS
    with np.load(checked(area/'training.npz',conv['training'])) as b:
        site=b['site'];fold=b['fold'];y=b['y'];ids=b['ids']
    with np.load(checked(area/'historical.npz',conv['groups']['historical']['output'])) as b:
        np.testing.assert_equal(b['ids'],ids)
        qsource={k:b[k] for k in ('neighbors','historical_boost')};ridge=b['ridge'][:,0]
    parts=[]
    for j,group in enumerate(groups):
        with np.load(checked(area/(group+'.npz'),conv['groups'][group]['output'])) as b:
            np.testing.assert_equal(b['ids'],ids[site==j]);parts.append({k:b[k] for k in ['last','scale','forced','flat','slope','receiving_boost']})
    merged={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    scalar={k:merged[k] for k in ('forced','flat','slope')};scalar.update(ridge=ridge,persistence=np.zeros(len(y)))
    qsource.update(receiving_boost=merged['receiving_boost'])
    files={};hashes={}
    for cohort in ('full','matched'):
        if cohort=='matched':
            while not all((stage/'public'/(group+'_'+e+'.json')).is_file() for group in GROUPS for e in ('chronos2','chronos3')):
                time.sleep(20)
        select=[];public={k:[] for k in ('chronos2','chronos3')}
        for j,group in enumerate(groups):
            group_rows=np.flatnonzero(site==j);take=np.arange(len(group_rows))
            if cohort=='matched':
                if j>=2:
                    packet=checked(stage/(group+'_public_input.npz'),earlier['groups'][group]['packet'])
                    with np.load(packet) as b:take=b['selected'];np.testing.assert_equal(b['ids'],ids[group_rows[take]])
                for e in public:
                    if j<2:
                        path=old/'public'/(group+'_'+e+'_p21.npz')
                        checked(path,historical[str(path.relative_to(old))]);key='step6_quantiles'
                    else:
                        path=stage/'public'/(group+'_'+e+'.npz');side=path.with_suffix('.json')
                        evidence=json.loads(side.read_text())
                        if (evidence['packet'],evidence['registration'])!=(digest(packet),digest(plan)):raise ValueError('Different native public inputs')
                        checked(path,evidence['bank']);key='terminal';hashes[str(side.relative_to(stage))]=digest(side)
                    raw=native_deciles(path,ids[group_rows[take]],key)
                    public[e].append((raw-merged['last'][group_rows[take],None])/merged['scale'][group_rows[take],None])
                    hashes[str(path)]=digest(path)
            select.extend(group_rows[take])
        chosen=np.array(select);ss=site[chosen]
        classical={k:v[chosen] for k,v in qsource.items()}
        if cohort=='matched':classical.update({k:np.concatenate(v) for k,v in public.items()})
        bank,params=bounded_blend(adapter,{k:v[chosen] for k,v in scalar.items()},classical,y[chosen],ss,fold[chosen],cohort=='matched')
        manifest=stage/(cohort+'_weights.json');save_json(manifest,params);files[manifest.name]=digest(manifest)
        receiving=chosen[ss>=2]
        for j,group in enumerate(GROUPS,start=2):
            rows=receiving[site[receiving]==j];mask=site[receiving]==j
            array=np.stack([v[mask] for v in bank.values()],axis=1)
            if not np.isfinite(array).all():raise ValueError('Invalid distribution')
            out=stage/'issued'/(group+'_'+cohort+'.npz')
            save_npz(out,dict(ids=ids[rows],quantiles=LEVELS,names=np.array(list(bank)),normalized=array,
                 last=merged['last'][rows],scale=merged['scale'][rows]))
            files[str(out.relative_to(stage))]=digest(out)
        proof[cohort]=dict(methods=len(bank),receiving=len(receiving),balanced_historical_labs=2)
    save_json(stage/'issued.json',dict(groups=proof,files=files,original_public=hashes,conventional=digest(stage/'conventional.json'),
        registration=digest(plan),mix_code=digest(Path(__file__)),new_terminal_observations=0))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:3]))
