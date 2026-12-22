"""Audit target-level confidence of the frozen H1 joint model using independent donors."""
import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from competitive_crispri import dump,load


def agreement(signatures,minimum=300):
    # A missing donor pair contributes the preassigned neutral correlation of zero.
    total=0.;observed=0;eligible=0
    for one,two in combinations(signatures,2):
        if not {'nour','feng_genome'}.intersection((one,two)):continue
        eligible+=1
        x,y=signatures[one],signatures[two];ok=np.isfinite(x)&np.isfinite(y)
        if ok.sum()<minimum:continue
        a=rankdata(x[ok]);b=rankdata(y[ok]);a-=a.mean();b-=b.mean()
        denominator=np.linalg.norm(a)*np.linalg.norm(b)
        if denominator>0:
            total+=float(a@b/denominator);observed+=1
    if not eligible:raise ValueError('At least two donors, including a pluripotent donor, are required')
    return total/eligible,observed


def rank_targets(values):
    # The tie break is independent of the order of the input and the outcome labels.
    return sorted(values, key=lambda name: (-values[name], sha256(('h1-confidence-v1/'+name).encode()).digest()))


def top_half(values):
    if not values or len(values)%2:raise ValueError('Expected an even, nonempty panel')
    return rank_targets(values)[:len(values)//2]


def source_centers(sources,targets,genes,training):
    positions={g:j for j,g in enumerate(genes)}
    centers={}
    for key,matrix in sources.items():
        baseline=matrix[training].astype(float)
        for i,row in enumerate(training):
            if targets[row] in positions:baseline[i,positions[targets[row]]]=np.nan
        n=np.isfinite(baseline).sum(axis=0)
        centers[key]=np.divide(np.nansum(baseline,axis=0),n,out=np.full(len(genes),np.nan),where=n>0)
    return centers


def features(raw,subsets,out,export=None):
    from competitive_arc_reference_kolf import add_donors
    from competitive_de_rank import split_names
    from competitive_luan import index
    registry=load(raw/'axis.json.gz');targets=registry['targets'];genes=registry['genes']
    parts={k:split_names(raw,s) for k,s in [('training','Training'),('validation','Validation'),('test','Test')]}
    training=index(targets,parts['training']);sources=add_donors(raw,subsets,targets,genes)
    centers=source_centers(sources,targets,genes,training);positions={g:j for j,g in enumerate(genes)}
    if export is not None:np.savez_compressed(export,genes=np.asarray(genes),sources=np.asarray(list(sources)),**centers)
    for key,matrix in sources.items():
        sources[key]=matrix.astype(float)-centers[key]
        for i,t in enumerate(targets):
            if t in positions:sources[key][i,positions[t]]=np.nan
    report={}
    for split in ('validation','test'):
        values={};valid_pairs={}
        for name,i in zip(parts[split],index(targets,parts[split])):
            values[name],valid_pairs[name]=agreement({k:x[i] for k,x in sources.items()})
        report[split]=dict(values=values,valid_pairs=valid_pairs,selected=top_half(values))
    dump(out,dict(splits=report,observed_sources=list(sources),plan_sha256=sha256((Path(__file__).resolve().parents[1]/'docs/competitive_confidence_plan.md').read_bytes()).hexdigest()))


def comparisons(per_target,high,tests=True):
    high=np.asarray(high,bool);n=len(high);hi=np.flatnonzero(high);lo=np.flatnonzero(~high)
    if len(hi)!=len(lo):raise ValueError('Unbalanced coverage')
    rng=np.random.default_rng(149253);bhi=rng.choice(hi,(10000,len(hi)));blo=rng.choice(lo,(10000,len(lo)))
    # Each permutation reassigns the same number of targets to the putatively reliable group.
    random_halves=np.argsort(rng.random((10000,n)),axis=1)[:,:len(hi)]
    output={}
    for key,v in per_target.items():
        x=np.asarray(v,float);upper,lower=x[high].mean(),x[~high].mean();difference=upper-lower
        report=dict(selected=float(upper),unselected=float(lower),all=float(x.mean()),selected_minus_unselected=float(difference),selected_minus_all=float(upper-x.mean()))
        if tests and key in ('des','pds'):
            ci=np.quantile(x[bhi].mean(axis=1)-x[blo].mean(axis=1),[.025,.975]);null=2*(x[random_halves].mean(axis=1)-x.mean())
            report.update(hi_lo_ci95=ci.tolist(),hi_all_ci95=(ci/2).tolist(),one_sided_randomization_p=float((1+np.sum(null>=difference-1e-14))/(1+len(null))))
        output[key]=report
    return output


def assess(frozen,original,split,out,selection=None,luan_des=None,luan_bulk=None):
    locked=load(frozen);features=locked['splits'][split];scores=load(original);names=scores['targets']
    if set(names)!=set(features['values']) or scores['selected']['physical']!='signed25':raise ValueError('Unexpected H1 predictor or targets')
    selected=features['selected'];high=np.isin(names,selected)
    if len(selected)!=len(names)//2 or selected!=top_half(features['values']):raise ValueError('Wrong selected set')
    native=scores['models']['signed25']['per_target'];summary=comparisons(native,high)
    passed=all(summary[k]['selected_minus_unselected']>0 for k in ('des','pds'))
    report=dict(split=split,feature_sha256=sha256(frozen.read_bytes()).hexdigest(),source_sha256=sha256(original.read_bytes()).hexdigest(),
                targets=names,selected=selected,full_panel_size=len(names),outcomes=summary,both_means_higher=passed)
    if selection is not None:
        saved=load(selection)
        if saved['split']!='validation' or saved['feature_sha256']!=report['feature_sha256']:raise ValueError('Validation decision or feature bank changed')
        report.update(validation_endorsed=saved['both_means_higher'],validation_sha256=sha256(selection.read_bytes()).hexdigest())
        de=load(luan_des);bulk=load(luan_bulk)
        if names!=de['targets'] or names!=bulk['targets']:raise ValueError('Published comparator axis mismatch')
        published={'des':de['methods']['Luan_V5']['per_target_des'],'pds':bulk['metrics']['Luan_V5']['pds']}
        report['luan']=comparisons(published,high)
        report['joint_minus_luan']=comparisons({k:np.asarray(native[k])-v for k,v in published.items()},high)
    dump(out,report)
    print(split,len(selected),len(names),{k:(v['selected'],v['unselected'],v['all']) for k,v in summary.items()},passed,flush=True)


def panel(model,donors,out):
    """Apply frozen donor-only gene references to a batch of new perturbation signatures."""
    with np.load(model) as fitted,np.load(donors) as external:
        expected=fitted['genes'].tolist();genes=external['genes'].tolist();targets=external['targets'].tolist()
        if len(set(targets))!=len(targets):raise ValueError('Duplicate perturbation')
        at={g:i for i,g in enumerate(genes)};reference={g:i for i,g in enumerate(expected)}
        if len(at)!=len(genes) or not set(at).issubset(reference):raise ValueError('Unrecognized or duplicate donor readout')
        columns=[reference[g] for g in genes]
        sources=fitted['sources'].tolist();centered={}
        for k in sources:
            if k not in external:continue
            values=external[k].astype(float)
            if values.shape!=(len(targets),len(genes)) or np.isinf(values).any():raise ValueError('Invalid donor matrix')
            centered[k]=values-fitted[k][columns]
            for i,name in enumerate(targets):
                if name in at:centered[k][i,at[name]]=np.nan
        if not centered:raise ValueError('No compatible named donor sources')
        absent=np.full(len(genes),np.nan);values={};valid={}
        for i,name in enumerate(targets):
            rows={k:(centered[k][i] if k in centered else absent) for k in sources}
            values[name],valid[name]=agreement(rows)
    dump(out,dict(selected=top_half(values),values=values,valid_pairs=valid,eligible_pairs=9))


def population(frozen,mean_val,mean_test,pop_val,pop_test,out):
    data=load(frozen);report={}
    for split,initial,variable in [('validation',mean_val,pop_val),('test',mean_test,pop_test)]:
        base=load(initial);other=load(variable);selected=data['splits'][split]['selected'];names=other['targets']
        if selected!=base['selected'] or base['targets']!=names or other['selection']['winner']!='signed25_empirical':
            raise ValueError('Underlying forecasts, ranked subset or target axis changed')
        high=np.isin(names,selected);x=other['per_target']['signed25_empirical'];same=other['per_target']['signed25_tiled']
        outcomes=comparisons(x,high)
        tiled=comparisons(same,high,False)['des']
        if any(not np.isclose(tiled[k],base['outcomes']['des'][k],atol=1e-12) for k in ('selected','unselected','all')):
            raise ValueError('Historical tiled comparison differs')
        differences={k:np.asarray(x[k])-same[k] for k in x}
        report[split]=dict(outcomes=outcomes,empirical_minus_tiled=comparisons(differences,high),
                           selected=selected,source_sha256=sha256(variable.read_bytes()).hexdigest(),mean_confidence_sha256=sha256(initial.read_bytes()).hexdigest())
    dump(out,dict(splits=report,feature_sha256=sha256(frozen.read_bytes()).hexdigest()))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest='mode',required=True)
    for cmd,fields in [('features',('raw','subsets','output')),('validation',('frozen','original','output')),('test',('frozen','original','output','selection','luan_des','luan_bulk')),('panel',('model','donors','output')),('population',('frozen','mean_val','mean_test','pop_val','pop_test','output'))]:
        spec=sub.add_parser(cmd)
        for field in fields:spec.add_argument(field,type=Path)
        if cmd=='features':spec.add_argument('--export',type=Path)
    a=cli.parse_args()
    if a.mode=='features':features(a.raw,a.subsets,a.output,a.export)
    elif a.mode=='panel':panel(a.model,a.donors,a.output)
    elif a.mode=='population':population(a.frozen,a.mean_val,a.mean_test,a.pop_val,a.pop_test,a.output)
    else:assess(a.frozen,a.original,a.mode,a.output,getattr(a,'selection',None),getattr(a,'luan_des',None),getattr(a,'luan_bulk',None))
