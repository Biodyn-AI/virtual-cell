"""Score the prospectively fixed p21 imputation methods and their between-well uncertainty."""
import inspect
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

from repeat_p21_cdk2_rank122_recovery import verify
from repeat_p21_cdk2_rank122_sources import FIELDS
from repeat_p21_probability_review import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def summarize(units,names,iterations=5000):
    candidate=names.index('candidate')
    controls=np.array([i for i in range(len(names)) if i!=candidate])
    rng=np.random.default_rng(122)
    observed=[];correlations=[];valid=[]
    for well,target,forecasts in units:
        rows=np.isfinite(target)
        raw=target[rows];values=forecasts[rows]
        if len(raw)<2 or not np.isfinite(values).all():raise ValueError('Insufficient paired protein data')
        rank=(rankdata(raw)-.5)/len(raw)
        observed.append(abs(rank[:,None]-values).mean(0))
        ordered=rankdata(values,axis=0);centered=ordered-ordered.mean(axis=0)
        denominator=np.sqrt((centered**2).sum(axis=0)*np.square(rank-rank.mean()).sum())
        correlations.append(np.divide((rank-rank.mean())@centered,denominator,
                            out=np.full(len(names),np.nan),where=denominator>0))
        valid.append((raw,values))
    mae=np.mean(observed,axis=0);best=controls[np.argmin(mae[controls])]
    reps=np.empty((iterations,len(names)))
    for j in range(iterations):
        losses=[]
        for i in rng.integers(len(valid),size=len(valid)):
            raw,forecast=valid[i];index=rng.integers(len(raw),size=len(raw))
            rank=(rankdata(raw[index])-.5)/len(raw)
            losses.append(np.abs(rank[:,None]-forecast[index]).mean(axis=0))
        reps[j]=np.mean(losses,axis=0)
    def ci(a):return np.percentile(a,[2.5,97.5]).tolist()
    field={};correlations=np.asarray(correlations)
    for i,name in enumerate(names):
        finite=correlations[np.isfinite(correlations[:,i]),i]
        field[name]=dict(mae=float(mae[i]),mae_ci=ci(reps[:,i]),
                         gain_for_candidate=float(mae[i]-mae[candidate]),gain_ci=ci(reps[:,i]-reps[:,candidate]),
                         spearman=(float(np.mean(finite)) if len(finite)==len(valid) else None))
    gain=reps[:,controls].min(axis=1)-reps[:,candidate]
    return dict(observed_cells=sum(len(v[0]) for v in valid),physical_units=len(valid),
                candidate_rank=1+int(np.sum(mae[controls]<mae[candidate])),strongest=names[best],
                gain=float(mae[best]-mae[candidate]),strongest_reselected_ci=ci(gain),
                strongest_reselected_nonpositive_fraction=float((1+np.sum(gain<=0))/(iterations+1)),
                physical_unit_one_sided_sign_resolution=2.**-len(valid),field=field,bootstrap_draws=iterations)


def score(folder,repo,only_groups=None):
    frozen=verify(folder,'issue')
    truth=json.loads((folder/'evaluation.json').read_text())
    if truth['source']!=frozen['release']:raise ValueError('F122 readout precedes forecast issue')
    archive=json.loads((folder/'issued.json').read_text())['groups']
    packed={};methods=None;coverage={}
    for site,field in FIELDS:
        group=site+'_'+field
        out=folder/'evaluation'/(group+'.npz');p=folder/'predictions'/out.name
        if digest(out)!=truth['groups'][group]['output'] or digest(p)!=archive[group]['issued']:
            raise ValueError('Changed native antibody readout or original projection')
        with np.load(out) as y,np.load(p) as b:
            np.testing.assert_equal(b['ids'],y['ids'])
            if methods is None:methods=b['names'].tolist()
            np.testing.assert_equal(methods,b['names'])
            packed[group+'_values']=b['values'];packed[group+'_y']=y['y']
            coverage[group]=dict(issued=len(y['ids']),observed=int(np.isfinite(y['y']).sum()))
            if site=='london':
                with np.load(folder/'roster'/out.name) as r:
                    sel=r['fold']<0;np.testing.assert_equal(r['ids'][sel],b['ids']);yx=r['centers'][sel]
                    packed[group+'_quadrant']=(yx[:,0]>=367.5).astype(int)*2+(yx[:,1]>=367.5)
    packed['names']=np.array(methods)
    subsets={g:[g] for g in coverage}
    subsets.update(boulder_primary=['boulder_'+str(i) for i in range(4,9)],boulder_scalar=['boulder_'+str(i) for i in range(1,4)],
                   boulder_all=['boulder_'+str(i) for i in range(1,9)])
    code='import numpy as np\nfrom scipy.stats import rankdata\nimport io,sys,json\n'+inspect.getsource(summarize)+"""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
    groups=b['groups'].tolist()
    report=summarize([(g,b[g+'_y'],b[g+'_values']) for g in groups],b['names'].tolist())
    if len(groups)==1 and groups[0]+'_quadrant' in b:
        g=groups[0];block=b[g+'_quadrant'];y=b[g+'_y'];v=b[g+'_values'];valid=np.isfinite(y)
        r=np.full(len(y),np.nan);r[valid]=(rankdata(y[valid])-.5)/valid.sum()
        names=b['names'].tolist();j=names.index('candidate');rival=names.index(report['strongest'])
        report['spatial_quadrants']=[]
        for q in range(4):
            keep=(block==q)&valid
            gains=abs(v[keep,rival]-r[keep])-abs(v[keep,j]-r[keep])
            report['spatial_quadrants'].append(dict(quadrant=q,observed=int(keep.sum()),gain=float(gains.mean()) if len(gains) else None))
    print(json.dumps(report,allow_nan=False))
"""
    adapter=folder.parents[2]/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    reports={}
    (folder/'scores').mkdir(exist_ok=True)
    if only_groups is not None and not set(only_groups)<=set(subsets):raise ValueError('Unknown source cohort')
    for name,groups in subsets.items():
        if only_groups is not None and name not in only_groups:continue
        dest=folder/'scores'/(name+'.json')
        if not dest.is_file():
            buf=io.BytesIO()
            np.savez_compressed(buf,names=packed['names'],groups=np.array(groups),
                                **{k:v for k,v in packed.items() if any(k.startswith(g+'_') for g in groups)})
            report=json.loads(remote(adapter,code,'score',buf.getvalue()))
            save_json(dest,dict(issue=frozen['release'],groups=groups,outcomes=digest(folder/'evaluation.json'),metrics=report))
        saved=json.loads(dest.read_text())
        if saved['issue']!=frozen['release'] or saved['groups']!=groups or saved['outcomes']!=digest(folder/'evaluation.json'):
            raise ValueError('Earlier scores have different provenance')
        reports[name]=saved['metrics']
    if only_groups is not None:return
    final=dict(issue=frozen['release'],groups=reports,coverage=coverage,family_threshold=.05/(122*123),
               primary=['boulder_primary','london_WT'],target_lab_calibration_per_well=32)
    save_json(folder/'results.json',final)
    save_json(repo/'results/repeat_p21_cdk2_rank122_summary.json',dict(issue=final['issue'],all_results=digest(folder/'results.json'),
              primary={k:reports[k] for k in final['primary']},coverage=coverage))


if __name__=='__main__':score(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
