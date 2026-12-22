"""Purely synthetic checks for the control-only assessment."""
import numpy as np
import pytest
from scipy import stats

from scripts import systems_redistribution_blind_assessment as blind


def fixture():
    y=np.array([[0.,2.,-3.],[0.,0.,1.],[2.,-2.,1.],[3.,-4.,0.]])
    p=np.stack([y*.75,np.zeros_like(y),-y,np.roll(y,1,axis=0)])
    return y,p


def test_signed_descriptors_use_average_tied_ranks_and_include_zero():
    y,p=fixture()
    y=y.ravel()
    for estimate,row in zip(p.reshape(len(p),-1),blind.describe(y,p.reshape(len(p),-1)),strict=True):
        assert row['mae']==pytest.approx(np.abs(estimate-y).mean())
        assert row['bias']==pytest.approx((estimate-y).mean())
        assert row['mse']==pytest.approx(np.square(estimate-y).mean())
        agree=np.sign(y)==np.sign(estimate)
        assert row['sign_agreement']==pytest.approx(agree.mean())
        assert row['sign_nonzero']==pytest.approx(agree[y!=0].mean())
        if np.ptp(estimate):
            assert row['spearman']==pytest.approx(stats.spearmanr(y,estimate).statistic)
            assert row['pearson']==pytest.approx(stats.pearsonr(y,estimate).statistic)
        else:
            assert row['spearman'] is None and row['pearson'] is None


def test_undefined_correlations_are_explicit_and_no_row_dropped():
    y,p=fixture()
    row=blind.describe(np.zeros_like(y.ravel()),p.reshape(len(p),-1))[0]
    assert row['sign_nonzero'] is None and row['spearman'] is None and row['pearson'] is None
    y[0,0]=np.nan
    with pytest.raises(ValueError):
        blind.describe(y.ravel(),p.reshape(len(p),-1))


def test_every_pair_mixed_before_scoring_and_all_mae_ranks():
    y,p=fixture()
    names,spec=blind.build_field(['first','zero','inverse','rotated'])
    rows=blind.descriptors(y,p,spec)
    assert len(rows)==len(names)
    mae=[]
    for j,(a,b,w) in enumerate(spec):
        estimate=p[a]*w+p[b]*(1-w)
        mae.append(np.abs(estimate-y).mean())
        assert rows[j]['mae']==pytest.approx(mae[-1])
    order=sorted(range(len(rows)),key=lambda i:(mae[i],i))
    assert [rows[i]['rank'] for i in order]==list(range(1,len(rows)+1))
    inverse=names.index('50%:first+inverse')
    assert rows[inverse]['spearman']==pytest.approx(-1.)


def test_numerical_duplicates_retain_the_issued_order():
    y,p=fixture()
    _,spec=blind.build_field(['a','b','c'])
    rows=blind.descriptors(y,p[[1,1,1]],spec)
    assert [r['rank'] for r in rows]==list(range(1,len(spec)+1))


def test_complete_competition_and_matched_controls():
    names,spec,groups=blind.field()
    assert len(spec)==len(names)==37842
    assert names[:159]==blind.METHODS
    for model,g in groups.items():
        assert [len(g[k]) for k in ('unrestricted','field','own_pairs','singles','pairs')]==[37841,37367,474,158,37683]
        assert [len(g[k]) for k in ('controls','external','matched')]==[33227,19780,35]
        assert sorted([*g['field'],*g['own_pairs']])==g['unrestricted'].tolist()
        assert {names[i] for i in g['matched'] if i<159}==set(blind.MATCHED)
        assert not any(names.index(model) in ids for ids in g.values())


def test_rank_measured_errors_with_first_entry_tie_break():
    point=np.array([.3,.4,.1,.3,.2])
    np.testing.assert_array_equal(blind.ranks(point),[3,5,1,4,2])


def test_paired_search_matches_all_chromosome_draws():
    y,p=fixture()
    chrom=np.array(['1','2','1','X'])
    individuals=[*blind.NOMINEES,'688.zero','other']
    labels,spec=blind.build_field(individuals)
    x=np.stack([np.abs(w*p[a]+(1-w)*p[b]-y).mean(1) for a,b,w in spec])
    sums=np.stack([x[:,chrom==c].sum(1) for c in sorted(set(chrom))])
    counts=np.unique(chrom,return_counts=True)[1]
    groups={m:{'unrestricted':np.delete(np.arange(len(spec)),i),'field':np.array([2,3])}
            for i,m in enumerate(blind.NOMINEES)}
    reference=sums[:,0]+.1
    rows=blind.compare(sums,counts,reference,labels,4,groups,107)
    draws=blind.external.draws_for(len(counts),107,689)
    losses=draws@sums/(draws@counts)[:,None]
    for m,opponents in groups.items():
        i=labels.index(m)
        for group,ids in opponents.items():
            r=rows[m][group]
            a=losses[:,ids].min(1)-losses[:,i]
            np.testing.assert_allclose(r['omissions'],a[1:4],atol=2e-15)
            np.testing.assert_allclose([r['lower_99_375'],r['upper_99_375']],np.quantile(a[4:],[.003125,.996875]))
            assert r['winner']==labels[ids[losses[0,ids].argmin()]]
            if r['gain']>0:
                assert '37842' in r['search']['lower']
    assert rows[blind.PRIMARY]['688.zero']['gain']>0


def test_decisions_require_both_lead_fields_and_preserve_secondary():
    sites={site:{level:{m:{k:True for k in blind.LEAD} for m in blind.NOMINEES}
                 for level in blind.external.LEVELS} for site in blind.external.SITES['drug']}
    sites['MontrealD']['98_75'][blind.PRIMARY]['unrestricted']=False
    assert blind.decision('drug',sites)['primary']
    for level in ('98_75','99_375'):
        sites['MontrealC'][level][blind.PRIMARY]['field']=False
    assert blind.decision('drug',sites)==dict(primary=False,secondary=True,simultaneous=False)
    del sites['NYU']
    with pytest.raises(ValueError):
        blind.decision('drug',sites)


def test_repeat_rule_keeps_both_models():
    rows={m:{k:{'gain':0.} for k in blind.LEAD} for m in blind.NOMINEES}
    assert not blind.repeat(rows)
    rows[blind.SECONDARY]['field']['gain']=.01
    assert blind.repeat(rows)
    with pytest.raises(ValueError):
        blind.judge({'16384':rows},(16384,65536))


def fabricated(r=3):
    chromosome=np.repeat(['1','2','X','Y'],2)
    raw=np.random.default_rng(42).poisson(1.7,size=(8,2,2,r)).astype(float)
    meta=dict(common=np.arange(8),chromosome=chromosome,groups=blind.external.core.profile.split.split_axis(chromosome))
    refs=[dict(meta,pair=raw[:,0,:,j].copy()) for j in range(r)]
    p=np.random.default_rng(99).standard_normal((159,8,r))
    p[:115,:,:]=p[:115,:,:1]
    p[blind.METHODS.index('688.zero')]=0.
    controls=dict(meta,labels=blind.CONTROLS,predictions=p[:149])
    models=dict(meta,labels=blind.MODELS,predictions=p[149:])
    return refs,controls,models,raw


def test_visible_pairs_and_axis_identity():
    refs,control,model,raw=fabricated()
    chrom=refs[0]['chromosome']
    packet=blind.join_bank(refs,control,model,chrom,8,4)
    assert packet['predictions'].shape==(159,8,3)
    blind.original(packet,raw,refs)
    for k in ('common','chromosome','groups','labels'):
        with pytest.raises(AssertionError):
            blind.join_bank(refs,control,dict(model,**{k:model[k][::-1]}),chrom,8,4)
    with pytest.raises(ValueError):
        blind.join_bank(refs,control,model,chrom,9,4)
    with pytest.raises(ValueError):
        blind.join_bank(refs,control,model,chrom,8,5)
    raw[:,1]+=10
    blind.original(packet,raw,refs)
    raw[0,0,1,1]+=.0001
    with pytest.raises(ValueError):
        blind.original(packet,raw,refs)
    raw[0,0,1,1]=refs[1]['pair'][0,1]+1
    with pytest.raises(AssertionError):
        blind.original(packet,raw,refs)


def test_no_hidden_or_crossed_controls_and_no_zero_drift():
    refs,control,model,raw=fabricated(2)
    chrom=refs[0]['chromosome']
    with pytest.raises(ValueError):
        blind.join_bank([dict(refs[0],target=raw),refs[1]],control,model,chrom,8,4)
    with pytest.raises(ValueError):
        blind.join_bank(refs,control,dict(model,predictions=model['predictions'][:,:,:1]),chrom,8,4)
    control['predictions'][1]=.1
    with pytest.raises(ValueError):
        blind.join_bank(refs,control,model,chrom,8,4)


def test_all_receipt_pins_mandatory_for_both_experiments():
    supplied={k:{'acquisition':'a'*64,'inputs':'b'*64,'controls':'c'*64,'model':'d'*64}
              for k in ('drug','state')}
    blind.check_pins(supplied)
    with pytest.raises(ValueError):
        blind.check_pins({'drug':supplied['drug']})
    for key in ('controls','model','inputs'):
        with pytest.raises(ValueError):
            blind.check_pins(dict(supplied,state=dict(supplied['state'],**{key:'0'})))


def test_task_boundaries_and_extra_authenticated_inventory(tmp_path):
    payload=dict(study=817,experiment='drug',methods=blind.CONTROLS,synthetic=False,inputs='held',lock='lock')
    member=tmp_path/'packet.npz'
    member.write_bytes(b'fake')
    meta=dict(payload,files={member.name:blind.sha(member)})
    blind.inventory(tmp_path,meta,payload,[member.name])
    for changed in [dict(payload,experiment='state'),dict(payload,inputs='other'),dict(payload,synthetic=True)]:
        with pytest.raises(ValueError):
            blind.inventory(tmp_path,meta,changed,[member.name])
    with pytest.raises(ValueError):
        blind.inventory(tmp_path,meta,payload,[member.name,'missing.txt'])
    member.write_bytes(b'different')
    with pytest.raises(ValueError):
        blind.inventory(tmp_path,meta,payload,[])


@pytest.mark.parametrize('r',[2,3])
def test_real_field_size_all_rotations_using_invented_counts(tmp_path,r):
    refs,control,model,raw=fabricated(r)
    packet=blind.join_bank(refs,control,model,refs[0]['chromosome'],8,4)
    names,spec,groups=blind.field()
    sealed=blind.panel(tmp_path,'fake',packet,raw,.1,names,spec,groups,(32,64))
    pin=blind.write(tmp_path/'sample.json',sealed)
    assert blind.receipt(tmp_path/'sample.json',pin)==sealed
    with np.load(tmp_path/'fake.npz') as z:
        assert z['rotation_sums'].shape==(r,4,37842)
        assert sorted(z['all_rank'].tolist())==list(range(1,37843))
        assert np.all(z['all_rank'][np.argsort(z['points'],kind='stable')]==np.arange(1,37843))
    for endpoint in ['all',*(label+str(i+1) for label in ('omit','drop') for i in range(r))]:
        outcome=sealed[endpoint]
        assert set(blind.METHODS)<=set(outcome['metrics'])
        for m in blind.NOMINEES:
            for run in outcome['runs'].values():
                assert (set(blind.METHODS)-{m})<=set(run[m])
                assert run[m]['field']['rivals']==37367
                for group in groups[m]:
                    assert run[m][group]['winner'] in outcome['metrics']
        assert outcome['metrics']['688.zero']['pearson'] is None
        assert outcome['metrics']['688.zero']['spearman'] is None
    if r==2:
        assert sealed['omit1']==sealed['drop2'] and sealed['omit2']==sealed['drop1']


def test_accept_only_complete_binding_for_release_chain(tmp_path,monkeypatch):
    experiment='drug'
    monkeypatch.setattr(blind,'BASE',tmp_path)
    monkeypatch.setattr(blind.external,'SITES',{'drug':{'NYU':2}})
    pins={'acquisition':'a'*64}
    controls,legacy,model,_=fabricated(2)
    roots={name:tmp_path/(blind.PREFIX+name) for name in ('inputs','controls','model')}
    locks={name:'1'*64 for name in roots}
    for key,number,packet,methods in [('inputs',816,None,None),('controls',817,legacy,blind.CONTROLS),
                                      ('model',818,model,blind.MODELS)]:
        out=roots[key]/experiment/('issued' if key=='inputs' else 'predictions')
        out.mkdir(parents=True)
        files={}
        core=dict(study=number,experiment=experiment,synthetic=False,lock=locks[key])
        if key=='inputs':
            core.update(acquisition=pins['acquisition'],sites={'NYU':2})
            for j,ref in enumerate(controls):
                path=out/f'NYU_{j}.npz'
                np.savez(path,**ref)
                files[path.name]=blind.sha(path)
        else:
            core.update(inputs=pins['inputs'],methods=methods)
            for k in ('NYU_primary','NYU_sensitivity'):
                (out/k).mkdir()
                path=out/k/'forecasts.npz'
                np.savez(path,**packet)
                files[k+'/forecasts.npz']=blind.sha(path)
        pins[key]=blind.write(out/'issued.json',dict(core,files=files))
    records=blind.releases(experiment,pins,locks)
    refs,control,model=blind.forecasts(experiment,'NYU_primary',records)
    np.testing.assert_array_equal(refs[0]['pair'],controls[0]['pair'])
    np.testing.assert_array_equal(control['predictions'],legacy['predictions'])
    np.testing.assert_array_equal(model['labels'],blind.MODELS)
    with pytest.raises(ValueError):
        blind.releases(experiment,dict(pins,acquisition='b'*64),locks)
    with pytest.raises(ValueError):
        blind.releases(experiment,pins,dict(locks,model='wrong'))


def test_both_release_chains_are_required_before_opening_any_target(tmp_path,monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(blind,'BASE',tmp_path)
    sites={'drug':{'NYU':2},'state':{'Brown':3}}
    monkeypatch.setattr(blind.external,'SITES',sites)
    monkeypatch.setattr(blind.external.core.atlas,'reference',
                        lambda:SimpleNamespace(chromosome=small_chrom))
    real_join=blind.join_bank
    monkeypatch.setattr(blind,'join_bank',lambda *args:real_join(*args,min_genes=8,min_chrom=4))
    locks={name:'1'*64 for name in ('inputs','controls','model')}
    registry={}
    for task,site in [('drug','NYU'),('state','Brown')]:
        refs,control,model,raw=fabricated(sites[task][site])
        small_chrom=refs[0]['chromosome']
        source=tmp_path/(blind.external.PREFIX+task)
        (source/'issued').mkdir(parents=True)
        freeze=source/'frozen.sha256'
        freeze.write_text('synthetic')
        file=source/'issued'/(site+'.npz')
        np.savez(file,common=refs[0]['common'],raw=raw)
        pins={}
        pins['acquisition']=blind.write(source/'issued/issued.json',dict(study=811 if task=='drug' else 814,
                  synthetic=False,lock=blind.sha(freeze),files={file.name:blind.sha(file)}))
        for kind,num,bank in [('inputs',816,None),('controls',817,control),('model',818,model)]:
            root=tmp_path/(blind.PREFIX+kind)/task/('issued' if num==816 else 'predictions')
            root.mkdir(parents=True)
            note=dict(study=num,experiment=task,synthetic=False,lock=locks[kind],files={})
            if num==816:
                note.update(acquisition=pins['acquisition'],sites=sites[task])
                for i,ref in enumerate(refs):
                    p=root/f'{site}_{i}.npz'
                    np.savez(p,**ref)
                    note['files'][p.name]=blind.sha(p)
            else:
                note.update(methods=bank['labels'],inputs=pins['inputs'])
                for panel in blind.external.panels(task):
                    (root/panel).mkdir()
                    p=root/panel/'forecasts.npz'
                    np.savez(p,**bank)
                    note['files'][panel+'/forecasts.npz']=blind.sha(p)
            pins[kind]=blind.write(root/'issued.json',note)
        registry[task]=pins
    for task in sites:
        _,assays,_=blind.prepare(task,registry,locks)
        assert set(assays)==set(sites[task])
    p.write_bytes(b'changed partner forecast')
    def blocked(*args):
        raise AssertionError('Should not reach target verification')
    monkeypatch.setattr(blind,'original',blocked)
    with pytest.raises(ValueError):
        blind.prepare('drug',registry,locks)
