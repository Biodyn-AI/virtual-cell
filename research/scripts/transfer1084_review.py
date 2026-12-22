"""Recompute the four 1084 panels from their archived local files only."""
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np


TRIAL='hybrid1084'
NAMES=('uniform','mean','plain','constrained','linear','trees','nearest','no_chem','rotated',TRIAL)
STUDIES={
    'ST000114':('Kentucky','AN000194','P493','13C-Glc',4,2),
    'ST001045':('Kentucky','AN001709','HCT116','13CGlc',2,3),
    'ST003123':('Wistar','AN005117','OMM1.3','U-13C6',6,3),
    'ST003148':('Wistar','AN005165','BT-474','[13C6] D-glucose',3,3)}
PINS={'freeze':'0137d3085b6a6896920a2d56762883a547d69a53f5f7a36340d3a97ce06c4947',
      'issued':'43c5f48037828999f9ef3a76896d7671dfc8323c2fd868dfc866ce2c497f1bfe',
      'scores':'fb3281f52135043073c55aff7115ea12a2ef6805b154fdc80af9277f8ac2e347'}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def indices(header):
    keys=[key.casefold() for key in header]
    order=[]
    for metabolite,n in [('lactate',4),('malate',5),('citrate',7)]:
        for i in range(n):
            suffix=[f'-13c{i}',f'-13c{i:02}',f' c13-label-{i}' if i else ' c12 parent']
            hits=[j for j,k in enumerate(keys) if k in [metabolite+s for s in suffix]]
            if len(hits)!=1:
                raise ValueError('Missing or duplicated channel')
            order.append(hits[0])
    return order


def read(header,rows,expected,use=None):
    order=indices(header)
    matches={}
    for row in rows:
        key=row[0]
        if len(row)!=len(header) or key in matches or expected.get(key)!=row[1].strip():
            raise ValueError('Sample join or experimental group changed')
        matches[key]=row
    if set(expected)!=set(matches):
        raise ValueError('Incomplete table')
    keys=list(expected) if use is None else [k for k,on in zip(expected,use,strict=True) if on]
    return np.array([[float(matches[k][j]) for j in order] for k in keys])


def decode(raw):
    keep=np.isfinite(raw).all(1)&(raw>=0).all(1)
    for begin,end in [(1,4),(5,9),(10,16)]:
        keep &= (raw[:,begin:end]>0).any(1)
    a,b,c=np.split(raw[keep],[4,9],axis=1)
    def unit(v):
        return v/v.sum(1,keepdims=True)
    # Derive labeled mass via the complementary M+0 fraction.
    citrate=unit(c)
    return keep,np.column_stack([unit(a),unit(b),1-citrate[:,0]]),citrate[:,1:]


def chem(query):
    # Marginalize which carbon leaves the three-carbon precursor.
    a=np.zeros((len(query),3))
    for k in range(4):
        for removed in range(3):
            a[:,k-int(removed<k)] += query[:,k]/3
    b=query[:,4:9]
    m=query[:,9]
    u,v=1-a[:,0],1-b[:,0]
    lo=np.zeros(len(m))
    hi=1/np.maximum(u,v)
    for _ in range(60):
        s=(lo+hi)/2
        under=1-(1-s*u)*(1-s*v)<m
        lo=np.where(under,s,lo)
        hi=np.where(under,hi,s)
    def condense(scale):
        p,q=[t*scale[:,None] for t in (a,b)]
        p[:,0]=1-scale*u
        q[:,0]=1-scale*v
        outer=p[:,:,None]*q[:,None,:]
        count=np.add.outer(np.arange(3),np.arange(5))
        return np.stack([outer[:,count==k].sum(1) for k in range(1,7)],axis=1)
    plain=condense(np.ones_like(m))
    return plain*(m/plain.sum(1))[:,None],condense(s),s


def losses(predictions,target):
    if set(predictions)!=set(NAMES):
        raise ValueError('Missing or extra forecast')
    bank={name:predictions[name] for name in NAMES}
    for left,right in combinations(NAMES[:-1],2):
        for k in (1,2,3):
            bank[f'{left}-{k/4:g}-{right}']=(k*bank[left]+(4-k)*bank[right])/4
    p=np.stack(list(bank.values()),axis=1)
    if not (np.isfinite(p).all() and p.min()>=0 and
            np.max(abs(p.sum(2)-target.sum(1)[:,None]))<1.e-12):
        raise ValueError('Nonphysical forecast or mass mismatch')
    # TV equals the positive part of the signed difference at fixed mass.
    return list(bank),np.maximum(p-target[:,None,:],0.).sum(2)


def balance(values,conditions):
    groups=np.unique(conditions)
    means=np.stack([values[conditions==c].mean(0) for c in groups])
    return means.mean(0),{c:np.delete(means,j,axis=0).mean(0) for j,c in enumerate(groups)}


def report(names,point):
    errors=dict(zip(names,point,strict=True))
    own=errors.pop(TRIAL)
    best=min(errors,key=errors.get)
    item=dict(loss=own,best=best,best_loss=errors[best],vs_best=1-own/errors[best])
    for key in ('no_chem','plain','constrained','rotated'):
        if key in errors:
            item['vs_'+key]=1-own/errors[key]
    return item


def decomposition(pred,target,scale,conditions):
    def average(x):
        return balance(x,conditions)[0]
    row=dict(scale_mean=average(scale),scale_below_one=int((scale<1.).sum()),
             mass_mean=average(target.sum(1)),mass_by_channel=average(target).tolist())
    for name in ['plain','constrained',TRIAL,'uniform-0.25-plain']:
        p=.25*pred['uniform']+.75*pred['plain'] if name.startswith('uniform-') else pred[name]
        diff=p-target
        row[name]=dict(signed=average(diff).tolist(),loss=average(abs(diff)*.5).tolist())
    return row


def verify_study(root,sid,meta,freeze,seen):
    program,aid,title,token,n,reps=STUDIES[sid]
    catalog=root/'catalog'
    tracer=root/'tracer'
    def read_meta(name):
        return json.loads((catalog/(name+'.json')).read_bytes())
    summary=read_meta(sid+'_summary')
    assert summary['study_id']==sid and program in summary['institute'] and title in summary['study_title']
    assert summary['license']=='CC BY-NC-ND' and summary['version']=='1'
    assert summary['study_title'] not in seen['titles'] and aid not in seen['analyses']
    seen['titles'].add(summary['study_title'])
    seen['analyses'].add(aid)
    analysis=read_meta(sid+'_analysis')
    entries=[analysis] if 'analysis_id' in analysis else analysis.values()
    assert sum(r['analysis_id']==aid and r['study_id']==sid for r in entries)==1
    fields=read_meta(aid+'_fields').values()
    assert all(r['study_id']==sid and r['analysis_id']==aid for r in fields)
    descriptions=[r['metabolite_name'] for r in fields]
    assert digest(catalog/(sid+'_factors.json'))==freeze['metadata'][sid]
    records=list(read_meta(sid+'_factors').values())
    ids={r['local_sample_id']:r['factors'].strip() for r in records}
    unique={r['mb_sample_id'] for r in records}
    assert len(records)==len(unique)==len(ids) and all(unique)
    assert all(r['study_id']==sid for r in records) and not unique&seen['ids']
    seen['ids'].update(unique)
    use=np.array([token in (key if sid=='ST000114' else group) for key,group in ids.items()])
    group=np.array(list(ids.values()))[use]
    assert list(Counter(group).values())==[reps]*n
    assert n*reps==freeze['roster'][sid]==meta['selected']==meta['valid']
    assert meta['conditions']==n and meta['site']==program and not any(meta['exclusion_flags'].values())
    assert meta['source'].endswith('/'+aid+'/datatable')
    source=tracer/(aid+'.datatable')
    assert digest(source)==meta['sha256']
    with source.open() as f:
        header,*rows=csv.reader(f,delimiter='\t')
    assert header[:2]==['Samples','Class']
    assert [header[j] for j in indices(header)]==[descriptions[j] for j in indices(descriptions)]
    raw=read(header,rows,ids,use)
    valid,query,target=decode(raw)
    assert valid.all()
    # Only for a cross-check, exercise the original receiver mapping with the six
    # positive citrate channels reversed. No fit or issue path runs here.
    from scripts.transfer1084 import profiles
    swapped=raw.copy()
    swapped[:,10:]=raw[:,10:][:,::-1]
    error=0.
    for values,truth in [(raw,target),(swapped,target[:,::-1])]:
        mask,x,y=profiles(values)
        np.testing.assert_array_equal(mask,valid)
        np.testing.assert_allclose(y,truth,atol=1.e-15,rtol=0.)
        error=max(error,float(abs(x-query).max()))
    assert error<1.e-14
    path=tracer/(sid+'.npz')
    assert digest(path)==meta['predictions']
    with np.load(path,allow_pickle=False) as f:
        pred=dict(f)
    plain,constrained,scale=chem(query)
    replay=max(abs(plain-pred['plain']).max(),abs(constrained-pred['constrained']).max())
    assert replay<1.e-12
    np.testing.assert_allclose(pred['uniform'],query[:,[-1]]*np.ones((1,6))/6,rtol=0.,atol=1.e-14)
    names,loss=losses(pred,target)
    mass=max(abs(p.sum(1)-query[:,9]).max() for p in pred.values())
    hashes={sha256(row.tobytes()).digest() for row in raw}
    assert len(hashes)==len(raw) and not hashes&seen['rows']
    seen['rows'].update(hashes)
    info=dict(program=program,analysis=aid,line=title,catalog=len(records),
              outside_roster=int((~use).sum()),valid=len(query),exclusions=0,conditions=n,
              per_condition=reps,mass_error=mass,chem_replay_error=replay,receiver_error=error,
              decomposition=decomposition(pred,target,scale,group))
    return names,balance(loss,group),info


def cases(samples):
    full=np.mean([p for p,drops in samples.values()],axis=0)
    yield '','',full
    for study,(point,drops) in samples.items():
        for group,omitted in drops.items():
            yield study,group,full+(omitted-point)/len(samples)


def check(scope,names,means,items,record):
    summary=items[0]
    assert set(record['errors'])==set(names)
    assert record['best']==summary['best']
    differences=[abs(record['errors'][k]-v) for k,v in zip(names,means,strict=True)]
    differences.extend(abs(record[k]-summary[k]) for k in ('vs_best','vs_no_chem'))
    if scope in ('Kentucky','Wistar'):
        assert record['omissions']==len(items)-1
        differences.append(abs(record['worst_omission']-min(x['vs_best'] for x in items[1:])))
    assert max(differences)<1.e-12
    return max(differences)


def passing(rows):
    return bool(rows[0]['vs_best']>=.01 and all(row['vs_best']>0 for row in rows[1:]))


def run(root,output):
    if not __debug__:
        raise ValueError('Run with assertions enabled')
    def receipt(key,suffix):
        path=Path('results/transfer1084'+suffix+'.json')
        assert digest(path)==PINS[key]
        if key!='scores':
            assert digest(root/'tracer'/(key+'.json'))==PINS[key]
        return json.loads(path.read_bytes())
    freeze=receipt('freeze','_freeze')
    issued=receipt('issued','_issued')
    results=receipt('scores','')
    assert digest(Path('scripts/score1084.py'))==issued['code']
    assert digest(Path('scripts/transfer1084.py'))==freeze['code']
    assert digest(Path('docs/transfer1084_plan.md'))==freeze['protocol']
    assert set(issued['studies'])==set(freeze['roster'])==set(STUDIES)==set(results['studies'])
    assert set(results['programs'])=={'Kentucky','Wistar'} and freeze['training_rows']==212
    samples,coverage={},{}
    seen={k:set() for k in ('rows','ids','analyses','titles')}
    for sid,meta in issued['studies'].items():
        labels,samples[sid],coverage[sid]=verify_study(root,sid,meta,freeze,seen)
        if len(samples)==1:
            names=labels
        assert labels==names and len(names)==118
    programs={lab:[sid for sid,meta in STUDIES.items() if meta[0]==lab] for lab in results['programs']}
    assert all(len(ids)==2 for ids in programs.values())
    scopes={**{s:[s] for s in samples},**programs,'both':list(samples)}
    panels,rows={},[]
    max_error=0.
    for scope,ids in scopes.items():
        packets={sid:samples[sid] for sid in ids}
        items=[]
        for sid,condition,point in cases(packets):
            info=report(names,point)
            items.append(dict(omit_study=sid,omit_condition=condition,**info))
            if not sid:
                full=point
            for other,loss in zip(names,point,strict=True):
                if other==TRIAL:
                    continue
                rows.append(dict(scope=scope,omit_study=sid,omit_condition=condition,
                          rival=other,winner=info['best'],hybrid_loss=info['loss'],
                          rival_loss=loss,absolute_gain=loss-info['loss'],gain_pct=100*(1-info['loss']/loss)))
        panels[scope]=items
        if scope!='both':
            record=results['studies' if len(ids)==1 else 'programs'][scope]
            max_error=max(max_error,check(scope,names,full,items,record))
    assert len(rows)==52*117
    csvfile=output/'transfer1084_review.csv'
    with csvfile.open('x') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    passed={lab:passing(panels[lab]) for lab in programs}
    result=dict(study=1084,secondary=True,original=PINS,review=digest(Path(__file__)),
                comparisons=len(rows),csv=digest(csvfile),max_score_delta=max_error,
                coverage=coverage,panels=panels,passed=passed,promising=all(passed.values()))
    with (output/'transfer1084_review.json').open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write('\n')
    print('All checks completed',len(rows),max_error,passed)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
