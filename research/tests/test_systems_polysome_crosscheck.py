"""Generated panels and deliberate corruption only. Never open external study files."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts import systems_polysome_crosscheck as check
from scripts import systems_polysome_evaluation as evaluator


def panel(r,position='arbitrary'):
    rng = np.random.default_rng(954+r)
    labels = [*evaluator.prior.LABELS,'fresh',evaluator.NOMINEE]
    chrom = np.array(['1','10','2','M','X','8','X']*8)
    raw = rng.integers(0,20,(len(chrom),2,2,r)).astype(float)
    raw[3] = 0.
    groups = evaluator.prior.old.split.split_axis(chrom)
    y,ref = evaluator.outcomes(raw,groups,.1)
    p = rng.normal(size=(*y.shape,len(labels)))
    if position=='winner':
        p[:]=y[:,:,None]+.75
        p[:,:,-1]=y+.1
    if position=='separate':
        p[:]=y[:,:,None]+.75
        p[:,:,-1]=y-.25
    if position=='tie':
        p[:,:,0]=p[:,:,1]=y
    return labels,p,raw,chrom,groups,y,ref


@pytest.mark.parametrize('r',[2,3,5])
def test_direct_observations_and_all_mixtures(r):
    labels,p,raw,chrom,g,y,ref = panel(r)
    names,spec,fields = check.roster(labels)
    expected,_,sets = evaluator.roster(labels,check.NOMINEE)
    assert names==expected and fields=={k:v.tolist() for k,v in sets.items()}
    np.testing.assert_array_equal(check.folds(chrom),g)
    baseline = check.change(raw[:,:,1],g,.1)
    np.testing.assert_array_equal(baseline,ref)
    np.testing.assert_allclose(check.complement(baseline),y)
    order,n,totals = check.statistics(p,y,ref,chrom,spec)
    assert list(order)==sorted(set(chrom))
    assert list(n)==[sum(chrom==c) for c in order]
    for j in (0,1,6,len(spec)-1):
        a,b,weight = spec[j]
        forecast = (p[:,:,a]*weight + p[:,:,b]*(4-weight))/4
        for i,c in enumerate(order):
            for k in range(r):
                assert totals[k,i,j]==pytest.approx(sum(abs(forecast[chrom==c,k]-y[chrom==c,k])))
                assert totals[k,i,-1]==pytest.approx(sum(abs(ref[chrom==c,k]-y[chrom==c,k])))


@pytest.mark.parametrize('r,position',[(2,'tie'),(3,'winner'),(5,'arbitrary'),(3,'separate')])
def test_full_synthetic_panel(r,position):
    labels,p,raw,chrom,g,y,ref = panel(r,position)
    sizes=(41,99)
    saved=evaluator.assess(labels,p,y,ref,chrom,sizes=sizes)
    # Round trip through sorted JSON, which need not preserve insertion order.
    saved=json.loads(json.dumps(saved,sort_keys=True,allow_nan=False))
    result=check.verify_panel(saved,labels,p,raw,chrom,.1,sizes)
    assert result==all(saved['comparisons'][k]['pass_site'] for k in ('all','separate','matched'))
    assert len(saved['runs'])==(2 if position in ('winner','separate') else 1)


def test_tampering_detected_and_no_substitute_labs():
    labels,p,raw,chrom,g,y,ref=panel(3,'winner')
    sizes=(13,23)
    saved=evaluator.assess(labels,p,y,ref,chrom,sizes=sizes)
    assert check.verify_panel(saved,labels,p,raw,chrom,.1,sizes)
    for path,bad in [(('rotation_sums',0,1,13),5.e5),(('runs','13','matched','best'),'bogus'),
                     (('runs','23','prior837','lower'),-5.e5),
                     (('runs','23','reference','omission_winners','M'),'zero'),
                     (('comparisons','singles','absolute_lower'),5.e5),
                     (('comparisons','all','pass_site'),False)]:
        altered=deepcopy(saved)
        row=altered
        for step in path[:-1]:
            row=row[step]
        row[path[-1]]=bad
        with pytest.raises(ValueError):
            check.verify_panel(altered,labels,p,raw,chrom,.1,sizes)
    saved['runs'].pop('23')
    with pytest.raises(ValueError):
        check.verify_panel(saved,labels,p,raw,chrom,.1,sizes)
    passes={f'{s}_polysome_{q}':s!='Curitiba' or q==1. for s in check.SITES['candidate'] for q in (.1,1.)}
    assert check.decisions('candidate',passes)==dict(primary=False,sensitivity=True)
    assert check.decisions('curie',{'Curie_polysome_0.1':True,'Curie_polysome_1.0':True})==dict(primary=None,sensitivity=None)
    with pytest.raises(ValueError):
        check.decisions('candidate',{})


def test_pinned_input_files_and_duplicate_keys(tmp_path):
    p=tmp_path/'lock.json'
    p.write_text('{"study": 841}')
    pin=check.sha(p)
    assert check.document(p,pin)=={'study':841}
    p.write_text('{"study": 844}')
    with pytest.raises(ValueError):
        check.document(p,pin)
    p.write_text('{"study":841,"study":844}')
    with pytest.raises(ValueError):
        check.document(p,check.sha(p))


def test_dominance_and_batch_boundaries_against_unpruned_draws():
    rng=np.random.default_rng(855)
    n=np.arange(20,40)
    sums=rng.integers(1,35,(len(n),85)).astype(float)
    sums[:,60:75]=sums[:,0:1]+1
    sums[:,76]=sums[:,0]
    fields={'everyone':list(range(80)),'subset':list(range(10,48)),'single':[77]}
    selected=check.best_costs(sums,fields,n,1031,81)
    w=np.random.default_rng(841).multinomial(len(n),np.full(len(n),1/len(n)),size=1031)
    values=w@sums/(w@n)[:,None]
    for k,ids in fields.items():
        np.testing.assert_array_equal(selected[k],values[:,ids].min(1))


def test_complete_group_chain_on_generated_bytes(tmp_path,monkeypatch):
    """Use a synthetic signed root, coding atlas and receipts. No study paths are opened."""
    home=tmp_path.resolve()
    def save(path,obj):
        path.write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
        return check.sha(path)
    group='curie'
    rawroot,forecastroot,output = [home/name for name in ('raw','forecast','scores')]
    for path in (rawroot/group/'private',rawroot/group/'visible',forecastroot/group,output/group):
        path.mkdir(parents=True)
    spec=dict(url='dummy',modified='date',size=7,header_sha256='e'*64,series='G',project='P')
    monkeypatch.setattr(check,'REPO',home)
    monkeypatch.setattr(check,'ATLAS',home/'axis.npz')
    chrom=(np.arange(19301)%23+1).astype(str)
    np.savez(check.ATLAS,chromosome=chrom)
    monkeypatch.setattr(check,'ATLAS_PIN',check.sha(check.ATLAS))
    code={}
    for key in ('scripts/systems_polysome_forecast.py','scripts/systems_polysome_evaluation.py',
                'scripts/systems_polysome_release.py','docs/repeat_systems_polysome_evaluation_plan.md'):
        path=home/key
        path.parent.mkdir(exist_ok=True)
        path.write_text('fixture')
        code[key]=check.sha(path)
    design='results/systems_polysome_complete_issued.json'
    (home/'results').mkdir()
    code[design]=save(home/design,dict(files={'Curie':spec}))
    codehash=check.canonical(code)
    monkeypatch.setattr(check,'READERS',{'candidate':codehash,'secondary':codehash})
    lock=home/'lock.json'
    lockpin=save(lock,dict(study=838,candidate=code,secondary=code,forecast=code,
                           release=code,assessment=code,plans=code))
    identity=dict(lock=lockpin,group=group,synthetic=False)
    source=dict(identity,source='Curie',study=838,origin=spec,etag=None,sha256='d'*64)
    source['receipt']=check.canonical(source)
    raw=np.random.default_rng(815).integers(0,200,(10000,2,2,3)).astype(float)
    axis=np.arange(10000,dtype=np.int64)
    visible=evaluator.release.visible(raw)
    private=rawroot/group/'private/Curie.npz'
    exposed=rawroot/group/'visible/Curie.npz'
    np.savez(private,common=axis,raw=raw)
    np.savez(exposed,axis=axis,visible=visible)
    rawpin=save(rawroot/group/'issued.json',dict(identity,study=838,sources={'Curie':source},
                private={private.name:check.sha(private)},visible={exposed.name:check.sha(exposed)}))
    labels=check.PRIOR+[check.NOMINEE]
    names,_,fields=evaluator.roster(labels,check.NOMINEE)
    files,records={},{}
    groups=evaluator.prior.old.split.split_axis(chrom[axis])
    for q in (.1,1.):
        key='Curie_polysome_'+str(q)
        y,ref=evaluator.outcomes(raw,groups,q)
        x=np.broadcast_to(np.arange(len(labels),dtype=float),(*y.shape,len(labels))).copy()
        x[:,:,1]=np.stack([evaluator.prior.old.assay(v,groups,q)[:,3] for v in visible],axis=1)
        x[:,:,2]=x[:,:,1]*.5
        p=forecastroot/group/(key+'.npy')
        np.save(p,x)
        files[p.name]=check.sha(p)
        records[key]=evaluator.assess(labels,x,y,ref,chrom[axis])
    fp=save(forecastroot/group/'issued.json',dict(identity,study=840,acquisition=rawpin,
            nominee=check.NOMINEE,labels=labels,axis={'Curie':check.sha256(axis.tobytes()).hexdigest()},files=files))
    sp=save(output/group/'scores.json',dict(study=841,group=group,lock=lockpin,acquisition=rawpin,
            forecasts=fp,labels=labels,nominee=check.NOMINEE,names=names,fields={k:v.tolist() for k,v in fields.items()},
            seed=841,panels=records,decisions=evaluator.decisions(group,records)))
    args=group,rawroot,forecastroot,output,lock,lockpin,rawpin,fp,sp
    assert check.audit(*args)['decisions']==dict(primary=None,sensitivity=None)
    # A bad last prediction member must fail even before the protected path is resolved.
    p.write_bytes(b'changed')
    original=check.sha
    def guard(path):
        assert path!=private
        return original(path)
    monkeypatch.setattr(check,'sha',guard)
    with pytest.raises(ValueError):
        check.audit(*args)
