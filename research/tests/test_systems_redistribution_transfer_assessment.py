"""Invented observations and forecasts only, with exhaustive arithmetic on small cases."""
import numpy as np
import pytest

from scripts import systems_redistribution_transfer_assessment as audit


def test_nested_competitor_order_and_components():
    names,spec,groups=audit.field()
    assert len(set(names))==len(spec)==47972
    assert names[:159]==audit.blind.METHODS
    assert names[159:171]==audit.ATLAS and names[171:179]==audit.TRANSPORT
    for m,g in groups.items():
        assert [len(g[k]) for k in ('unrestricted','field','own_pairs','matched','matched_single')]==[47971,47437,534,210,12]
        assert [len(g[k]) for k in ('controls','external','earlier_matched')]==[33227,19780,35]
        assert len(g['previous'])==37842-int(names.index(m)<159)
        assert sorted([*g['field'],*g['own_pairs']])==g['unrestricted'].tolist()
        assert {names[i] for i in g['matched_single']}==set(audit.ATLAS)
        assert not any(names.index(m) in ids for ids in g.values())


def toy():
    names=[*audit.NOMINEES,'688.zero','four','five','six']
    matrices=np.array([[4.,2.,4.,8.,1.,3.,5.],
                       [2.,6.,2.,3.,7.,6.,2.],
                       [3.,3.,3.,9.,7.,4.,5.],
                       [1.,4.,2.,9.,7.,3.,5.]])
    n=np.array([4,3,7,5])
    ref=np.array([5.,8.,5.,4.])
    groups={m:{'unrestricted':np.delete(np.arange(7),j),'field':np.delete(np.arange(5),j),
               'matched':np.array([3,4,5,6])} for j,m in enumerate(audit.NOMINEES)}
    return names,matrices,n,ref,groups


def test_all_interval_limits_and_omissions_against_brute_force():
    labels,x,n,ref,groups=toy()
    rows=audit.compare(x,n,ref,labels,5,groups,213)
    w=audit.external.draws_for(len(n),213,689)
    table=w@x/(w@n)[:,None]
    for m,opponents in groups.items():
        i=labels.index(m)
        for k,ids in opponents.items():
            r=rows[m][k]
            best=table[:,ids].min(1)
            winners=ids[table[:,ids].argmin(1)]
            gain=best-table[:,i]
            assert r['winner']==labels[winners[0]]
            assert r['omission_winners']==[labels[j] for j in winners[1:5]]
            assert r['gain']==pytest.approx(gain[0])
            np.testing.assert_allclose(r['omissions'],gain[1:5],atol=2.e-15)
            for level,p in zip(audit.LEVELS,[.025,.0125,.00625,.003125,.05/24],strict=True):
                for suffix,col in [('',gain),('_pct',100*gain/best)]:
                    a,b=np.quantile(col[5:],[p,1-p])
                    np.testing.assert_allclose([r['lower'+suffix+'_'+level],r['upper'+suffix+'_'+level]],
                                               [a,b],atol=1.e-12)
        assert rows[m]['reference']['gain']==pytest.approx((ref.sum()-x[:,i].sum())/n.sum())
    assert rows['reference']['688.zero']['gain']==pytest.approx((x[:,3].sum()-ref.sum())/n.sum())


def test_leave_out_only_exact_self_on_ties():
    labels,x,n,ref,groups=toy()
    rows=audit.compare(np.ones_like(x),n,ref,labels,5,groups,61)
    assert rows[labels[0]]['unrestricted']['winner']==labels[1]
    assert rows[labels[2]]['unrestricted']['winner']==labels[0]
    assert not audit.repeat(rows)


def test_no_cross_nominee_or_extra_cohort_substitution():
    def site():
        return {level:{m:{k:True for k in audit.LEAD} for m in audit.NOMINEES}
                for level in audit.LEVELS}
    full={'NYU':site(),'MontrealC':site(),'MontrealD':site()}
    full['NYU'][audit.DECISION][audit.NOMINEES[0]]['field']=False
    full['MontrealC'][audit.DECISION][audit.NOMINEES[1]]['unrestricted']=False
    full['MontrealD'][audit.DECISION][audit.NOMINEES[2]]['field']=False
    assert list(audit.decision('drug',full).values())==[False,False,True]
    del full['NYU']
    with pytest.raises(ValueError):
        audit.decision('drug',full)


def test_repeat_and_absence_of_relative_reference():
    y=np.ones(17)
    b=np.zeros_like(y)
    r=audit.summary('a','b','b',1,y,b,13)
    assert r['undefined']==13 and r['gain_pct'] is None
    assert r['lower_pct_'+audit.DECISION] is None
    labels,x,n,ref,groups=toy()
    x[:,2]=0.
    rows=audit.compare(x,n,ref,labels,5,groups,61)
    assert audit.repeat(rows)
    assert rows[labels[2]]['unrestricted']['search']['lower']['47972'] is None
    with pytest.raises(ValueError):
        audit.judge({'61':rows},(61,124))


def issued(r):
    chrom=np.repeat(['1','X','Y','2'],2)
    raw=np.random.default_rng(42).poisson(1.7,(8,2,2,r)).astype(float)
    axes=dict(common=np.arange(8),chromosome=chrom,groups=audit.external.core.profile.split.split_axis(chrom))
    refs=[dict(axes,pair=raw[:,0,:,i]) for i in range(r)]
    packets=[]
    for seed,labels in enumerate([audit.blind.CONTROLS,audit.blind.MODELS,audit.ATLAS,audit.TRANSPORT]):
        p=np.random.default_rng(seed).standard_normal((len(labels),8,r))
        if not seed:
            p[:115]=p[:115,:,:1]
            p[1]=0.
        packets.append(dict(axes,labels=labels,predictions=p))
    return raw,chrom,refs,packets


def test_new_banks_use_same_inputs_axis_and_order():
    _,atlas,refs,packets=issued(2)
    original=audit.blind.join_bank(refs,*packets[:2],atlas,8,4)
    expanded=audit.extend(original,*packets[2:])
    assert expanded['predictions'].shape==(179,8,2)
    np.testing.assert_array_equal(expanded['predictions'][:159],original['predictions'])
    for k in ('common','chromosome','groups','labels'):
        with pytest.raises(AssertionError):
            audit.extend(original,packets[2],dict(packets[3],**{k:packets[3][k][::-1]}))
    packets[2]['predictions'][0,1,1]=np.inf
    with pytest.raises(ValueError):
        audit.extend(original,*packets[2:])


def test_require_both_binding_sets():
    prior={'inputs':'a'*64,'acquisition':'b'*64,'controls':'c'*64,'model':'d'*64}
    pins={task:dict(prior,transfer_controls='e'*64,transfer_model='f'*64) for task in ('drug','state')}
    assert audit.base_registry(pins)==dict(drug=prior,state=prior)
    with pytest.raises(ValueError):
        audit.base_registry(dict(drug=pins['drug']))
    with pytest.raises(ValueError):
        audit.base_registry(dict(pins,state=prior))
    with pytest.raises(ValueError):
        audit.base_registry(dict(pins,state=dict(pins['state'],transfer_controls='bad')))


def test_signed_inventory_must_bind_816_for_both_additions(tmp_path,monkeypatch):
    monkeypatch.setattr(audit,'BASE',tmp_path)
    monkeypatch.setattr(audit.external,'SITES',{'drug':{'NYU':2}})
    _,_,_,packets=issued(2)
    pins={'inputs':'a'*64}
    locks={}
    for i,(name,methods) in enumerate([('controls',audit.ATLAS),('model',audit.TRANSPORT)]):
        root=tmp_path/(audit.PREFIX+name)/'drug/predictions'
        files={}
        for panel in ('NYU_primary','NYU_sensitivity'):
            folder=root/panel
            folder.mkdir(parents=True)
            np.savez(folder/'forecasts.npz',**packets[i+2])
            files[panel+'/forecasts.npz']=audit.sha(folder/'forecasts.npz')
        key='transfer_'+name
        locks[key]='f'*64
        pins[key]=audit.write(root/'issued.json',dict(study=821+i,experiment='drug',synthetic=False,
                    inputs=pins['inputs'],lock=locks[key],files=files,methods=methods))
    ledger=audit.additional('drug',pins,locks)
    first,second=audit.read_extra(ledger,'NYU_primary')
    np.testing.assert_array_equal(first['labels'],audit.ATLAS)
    np.testing.assert_array_equal(second['labels'],audit.TRANSPORT)
    with pytest.raises(ValueError):
        audit.additional('drug',dict(pins,inputs='wrong'),locks)
    with pytest.raises(ValueError):
        audit.additional('drug',pins,dict(locks,transfer_model='wrong'))


@pytest.mark.parametrize('r',[2,3])
def test_full_synthetic_banks_all_rotation_scores_and_diagnostics(tmp_path,r):
    raw,atlas,refs,packets=issued(r)
    original=audit.blind.join_bank(refs,*packets[:2],atlas,8,4)
    bank=audit.extend(original,*packets[2:])
    labels,spec,groups=audit.field()
    sample=audit.panel(tmp_path,'fake',bank,raw,.1,labels,spec,groups,(32,64))
    pin=audit.write(tmp_path/'sample.json',sample)
    assert audit.receipt(tmp_path/'sample.json',pin)==sample
    with np.load(tmp_path/'fake.npz') as z:
        assert z['rotation_sums'].shape==(r,4,47972)
        assert sorted(z['all_rank'].tolist())==list(range(1,47973))
        np.testing.assert_array_equal(z['all_rank'][np.argsort(z['points'],kind='stable')],np.arange(1,47973))
        y,_=audit.external.targets(raw,bank['groups'],.1)
        for i in (0,178,180,47971):
            a,b,w=spec[i]
            p=bank['predictions']
            assert z['points'][i]==pytest.approx(np.abs(w*p[a]+(1-w)*p[b]-y).mean())
    for name in ['all',*(k+str(j+1) for k in ('omit','drop') for j in range(r))]:
        panel=sample[name]
        assert panel['metrics']['688.zero']['pearson'] is None
        assert set(audit.METHODS)<=set(panel['metrics'])
        for m in audit.NOMINEES:
            for run in panel['runs'].values():
                assert set(audit.METHODS)-{m}<=set(run[m])
                assert len(run[m]['field']['omissions'])==4
                for key in groups[m]:
                    assert run[m][key]['winner'] in panel['metrics']
        assert set(panel['decisions'])==set(audit.LEVELS)
    if r==2:
        assert sample['omit1']==sample['drop2'] and sample['omit2']==sample['drop1']


def test_seal_outer_pairs_before_scoring(monkeypatch):
    prior={'inputs':'a'*64, 'acquisition':'b'*64,'controls':'c'*64,'model':'d'*64}
    pins={task:dict(prior,transfer_controls='e'*64,transfer_model='f'*64) for task in ('drug','state')}

    def extras(experiment,records,locks):
        if experiment=='state':
            raise ValueError('bad partner')
        return []

    def no_target(*args):
        raise AssertionError('Should not open either target')

    monkeypatch.setattr(audit,'additional',extras)
    monkeypatch.setattr(audit.blind,'prepare',no_target)
    with pytest.raises(ValueError,match='bad partner'):
        audit.prepare('drug',pins,{})
