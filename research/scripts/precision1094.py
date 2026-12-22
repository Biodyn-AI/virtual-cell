"""Reconcile 1084 datatables with the same four archived mwTab JSON records."""
import csv
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scripts import transfer1084 as locked, transfer1084_review as audit

PINS={
    'AN000194':'a25aab71f9e387339f8fa32016ffad1b6059eab8105ad97f5df2cf6b39151715',
    'AN001709':'1b8db5792915cebc6b434c62bc0cd0bf55664cd5f91d245925475c8856fbdcfb',
    'AN005117':'1eaa929af36596f55ef2f3fe4cf9ddeabb1a1092f7605e26e1522f4a28b00f4d',
    'AN005165':'7ac0287d2ae7d7eec3712433dcf4bd7c3812bdca88c779791091875b77547e9b'}


def unique_object(pairs):
    # Two archives repeat ancillary annotations. Never relax uniqueness on data rows.
    repeated={k for k,n in Counter(k for k,_ in pairs).items() if n>1}
    unused={'cell_type','replicate','protocol.id','RAW_FILE_NAME(Raw File Name)'}
    if repeated and ('Metabolite' in dict(pairs) or repeated-unused):
        raise ValueError('Ambiguous JSON key')
    return dict(pairs)


def native(obj,study,keys,samples,optional=frozenset()):
    meta=obj['METABOLOMICS WORKBENCH']
    if (meta['STUDY_ID'],meta['ANALYSIS_ID'],meta['VERSION'])!=(study,locked.STUDIES[study][1],'1'):
        raise ValueError('Changed analysis')
    roster=[s['Sample ID'] for s in obj['SUBJECT_SAMPLE_FACTORS']]
    if len(set(samples))!=len(samples) or sorted(samples)!=sorted(roster):
        raise ValueError('Changed roster')
    records=obj['MS_METABOLITE_DATA']['Data']
    names=[r['Metabolite'] for r in records]
    order=audit.indices(names)
    if [names[i] for i in order]!=keys:
        raise ValueError('Different channel strings')
    def number(x):
        if x=='':
            return None
        try:
            v=Decimal(x)
        except (InvalidOperation,TypeError) as exc:
            raise ValueError('Unrecognized mass intensity') from exc
        if not v.is_finite():
            raise ValueError('Invalid mass intensity')
        return v
    # A roster can include unused controls entirely absent from every measurement.
    absent={s for s in optional if all(s not in row for row in records)}
    if any(set(records[i])!=(set(samples)-absent)|{'Metabolite'} for i in order):
        raise ValueError('Changed sample columns')
    return np.array([[number(records[i].get(s,'')) for i in order] for s in samples],dtype=object)


def changes(old,new):
    pairs=[(x,y) for x,y in zip(old.flat,new.flat,strict=True) if y is not None]
    diffs=[abs(x-y) for x,y in pairs]
    return dict(cells=old.size,native_missing=old.size-len(pairs),
                missing_as_zero=sum(y is None and x==0 for x,y in zip(old.flat,new.flat)),
                positive_as_zero=sum(x==0 and y>0 for x,y in pairs),
                different=sum(d!=0 for d in diffs),exact=diffs.count(0),
                beyond_cent_rounding=sum(d>Decimal('.005') for d in diffs),
                max_abs=float(max(diffs,default=0)))


def frozen_fit(root,receipt):
    # Recreate the frozen source-only fit without invoking the 1084 writer.
    training=locked.historical(root)
    assert len(training[0])==receipt['training_rows']==212
    fit=locked.train(*training)
    f,kernels,linear,trees,truth,center=fit
    sha=hashlib.sha256()
    for a in [f,*kernels.values(),linear,truth,center]:
        sha.update(a.tobytes())
    for tree in trees.estimators_:
        for name in ['children_left','children_right','feature','threshold','value']:
            sha.update(getattr(tree.tree_,name).tobytes())
    assert sha.hexdigest()==receipt['model']
    return fit


def read_tables(root,source,sid):
    _,aid,_,count=locked.STUDIES[sid]
    with (source/'tracer'/(aid+'.datatable')).open() as f:
        header,*rows=csv.reader(f,delimiter='\t')
    order=audit.indices(header)
    records={r[0]:r for r in rows}
    keys=[r['local_sample_id'] for r in locked.roster(source,sid)]
    ids=keys+[k for k in records if k not in keys]
    assert len(ids)==len(records)==len(rows)
    old=np.array([[Decimal(records[k][i]) for i in order] for k in ids])
    path=root/'private'/(aid+'.mwtab')
    assert locked.digest(path)==PINS[aid]
    obj,=json.loads(path.read_bytes(),object_pairs_hook=unique_object,parse_float=Decimal)
    new=native(obj,sid,[header[i] for i in order],ids,optional=set(ids[count:]))
    info=dict(analysis=aid,sha256=PINS[aid],units=obj['MS_METABOLITE_DATA']['Units'],
              source='https://www.metabolomicsworkbench.org/rest/study/analysis_id/'+aid+'/mwtab',
              all_samples=changes(old,new),registered=changes(old[:count],new[:count]),
              missing_channels={header[i]:list(new[:count,j]).count(None) for j,i in enumerate(order)
                                if None in new[:count,j]})
    return old[:count].astype(float),new[:count].astype(float),np.array([records[k][1].strip() for k in keys]),info


def m2_check(pred,target,conditions):
    # Descriptive replay of the earlier M+2 check on complete native profiles.
    hybrid=pred[audit.TRIAL]
    shift=hybrid[:,1]-pred['constrained'][:,1]
    gap=(abs(hybrid-target)-abs(pred['plain']-target)).sum(1)/2
    means,_=audit.balance(np.column_stack([shift,hybrid[:,1]-target[:,1],gap]),conditions)
    return dict(correction_down=int((shift<0).sum()),correction=means[0],
                hybrid_bias=means[1],hybrid_minus_plain_tv=means[2])


def analyze(root):
    if not __debug__:
        raise ValueError('Assertions required')
    source=root.parent/'2026-12-22-expansion-1079'
    assert locked.digest(Path('docs/precision1094_plan.md'))=='869c4ed777b442dd2f950bcdbdb4f7915099c4f0fe596ea926eaf0358d369f62'
    receipts={}
    for k,suffix in [('freeze','_freeze'),('issued','_issued'),('scores','')]:
        path=Path('results/transfer1084'+suffix+'.json')
        assert locked.digest(path)==audit.PINS[k]
        if k!='scores':
            assert locked.digest(source/'tracer'/(k+'.json'))==audit.PINS[k]
        receipts[k]=json.loads(path.read_bytes())
    original=receipts['freeze']
    assert locked.digest(Path('scripts/transfer1084.py'))==original['code']
    assert locked.digest(Path('docs/transfer1084_plan.md'))==original['protocol']
    assert locked.digest(Path('scripts/score1084.py'))==receipts['issued']['code']
    fit=frozen_fit(root,original)
    seen={k:set() for k in ('rows','ids','analyses','titles')}
    studies={}
    panels={'original':{},'matched_rounded':{},'matched_native':{}}
    for sid,(_,aid,_,n) in locked.STUDIES.items():
        names,baseline,_=audit.verify_study(source,sid,receipts['issued']['studies'][sid],original,seen)
        panels['original'][sid]=baseline
        old,new,groups,info=read_tables(root,source,sid)
        usable,q,y=locked.profiles(new)
        valid,x,target=locked.profiles(old)
        assert valid.all() and usable.sum()*2>=n and len(set(groups[usable]))>=2
        pred=locked.apply(fit,x)
        with np.load(source/'tracer'/(sid+'.npz')) as file:
            for k,v in pred.items():
                np.testing.assert_array_equal(v,file[k])
        pnew=locked.apply(fit,q)
        keep,query,truth=audit.decode(new)
        np.testing.assert_array_equal(keep,usable)
        np.testing.assert_allclose(q,query,atol=1.e-14,rtol=0.)
        np.testing.assert_allclose(y,truth,atol=1.e-14,rtol=0.)
        plain,constrained,_=audit.chem(query)
        np.testing.assert_allclose(pnew['plain'],plain,atol=1.e-14,rtol=0.)
        np.testing.assert_allclose(pnew['constrained'],constrained,atol=1.e-14,rtol=0.)
        info['native_m2']=m2_check(pnew,y,groups[usable])
        subset={k:p[usable] for k,p in pred.items()}
        for which,p,t in [('matched_rounded',subset,target[usable]),('matched_native',pnew,y)]:
            keys,loss=audit.losses(p,t)
            assert keys==names
            panels[which][sid]=audit.balance(loss,groups[usable])
        info.update(valid=int(usable.sum()),registered_n=n,conditions=len(set(groups)),
                    conditions_kept=len(set(groups[usable])),input_delta_max=abs(x[usable]-q).max(),
                    target_delta_max=abs(target[usable]-y).max(),
                    hybrid_delta_max=abs(subset[audit.TRIAL]-pnew[audit.TRIAL]).max())
        studies[sid]=info
    programs={lab:[s for s,v in locked.STUDIES.items() if v[0]==lab] for lab in ['Kentucky','Wistar']}
    scopes={**{sid:[sid] for sid in studies},**programs,'both':list(studies)}
    summaries={}
    for mode,samples in panels.items():
        summaries[mode]={}
        for scope,members in scopes.items():
            series=[point for _,_,point in audit.cases({sid:samples[sid] for sid in members})]
            reports=[audit.report(names,p) for p in series]
            if mode=='original' and scope!='both':
                record=receipts['scores']['programs' if scope in programs else 'studies'][scope]
                audit.check(scope,names,series[0],reports,record)
            gains=[r['vs_best'] for r in reports[1:]]
            summary=dict(**reports[0],omission_range=[min(gains),max(gains)],omissions=len(gains),
                         omissions_won=sum(int(g>0) for g in gains))
            if scope in programs:
                summary.update(passed=audit.passing(reports),omitted=reports[1:],
                               all_losses=dict(zip(names,series[0])))
            summaries[mode][scope]=summary
    return dict(locked_receipts=audit.PINS,verified_model=original['model'],methods=len(names),
                tables=studies,comparisons=summaries)


if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1])),indent=2,allow_nan=False))
