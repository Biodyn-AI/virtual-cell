"""Study 813 tests. Only synthetic measurements and predictions."""
import numpy as np
import pytest

from scripts import systems_redistribution_external_assessment as audit


def test_registered_roster_and_component_exclusions():
    names,spec,groups=audit.field()
    assert len(set(names))==len(spec)==57526 and names[:196]==audit.METHODS
    assert audit.METHODS.index(audit.PRIMARY)==191 and audit.METHODS.index(audit.SECONDARY)==184
    for m,g in groups.items():
        i=names.index(m)
        assert [len(g[k]) for k in ('unrestricted','field','own_pairs','refits_all','refits')]==[57525,56940,585,9800,9560]
        assert [len(g[k]) for k in ('matched','conventional','singles','refits_single')]==[12,925,195,80]
        assert len(g['original'])==51245-int(i<185)
        assert len(g['previous'])==52922-int(i<188)
        assert sorted([*g['field'],*g['own_pairs']])==g['unrestricted'].tolist()
        assert all(i not in spec[j][:2] for j in g['field'])
        assert all(min(spec[j][:2])>=115 for j in g['refits_all'])
        assert not any(i in v for v in g.values())


def toy():
    names=[audit.PRIMARY,audit.SECONDARY,'688.zero','other','mix']
    groups={m:{'unrestricted':np.delete(np.arange(5),i),'field':np.delete(np.arange(4),i),
               'refits_all':np.array([3,4]),'refits':np.array([3])}
            for i,m in enumerate(names[:2])}
    sums=np.array([[3.,4.,8.,1.,6.],[3.,5.,8.,7.,6.],[3.,3.,5.,8.,1.]])
    n=np.array([4,3,7])
    ref=np.array([4.,4.,1.])
    return names,groups,sums,n,ref


def test_every_interval_and_omission_against_naive_reselection():
    names,groups,sums,n,ref=toy()
    rows=audit.compare(sums,n,ref,names,4,groups,267,focus=names[:4])
    w=audit.draws_for(len(n),267,689)
    table=w@sums/(w@n)[:,None]
    for m,opponents in groups.items():
        i=names.index(m)
        for group,ids in opponents.items():
            row=rows[m][group]
            choice=ids[table[:,ids].argmin(1)]
            gain=table[:,ids].min(1)-table[:,i]
            np.testing.assert_allclose(row['omissions'],gain[1:4],atol=2e-15)
            assert row['omission_winners']==[names[j] for j in choice[1:4]]
            assert row['winner']==names[choice[0]]
            for level,p in zip(audit.LEVELS,[.025,.0125,.00625,.003125],strict=True):
                np.testing.assert_allclose([row['lower_'+level],row['upper_'+level]],np.quantile(gain[4:],[p,1-p]))
        assert rows[m]['reference']['gain']==pytest.approx((ref.sum()-sums[:,i].sum())/n.sum())
    assert rows['reference']['688.zero']['gain']==pytest.approx((sums[:,2].sum()-ref.sum())/n.sum())
    assert rows['other']['688.zero']['rivals']==1
    assert rows[audit.PRIMARY]['unrestricted']['search']['lower']['57526'] is None


def test_no_undefined_relative_tail_substitution():
    x=np.arange(35,dtype=float)
    y=x+1.
    y[-1]=0.
    row=audit.summarize('a','b','b',1,x,y,32)
    assert row['undefined']==1
    assert row['lower_pct_99_375'] is None and np.isfinite(row['lower_99_375'])


def test_targets_exclude_matching_index_for_two_and_three_rotations():
    for r in (2,3):
        raw=np.ones((12,2,2,r))
        raw[0,1,1,0]=7
        folds=np.arange(12)%4
        y,ref=audit.targets(raw,folds,1.)
        assert y[0,0]==0. and ref[0,0]==2.
        np.testing.assert_allclose(y[0,1:],2/(r-1))
        raw[4,0,1,0]=99.
        np.testing.assert_array_equal(y[0],audit.targets(raw,folds,1.)[0][0])


def test_strict_rules_cannot_substitute_secondary_or_extra_site():
    def site():
        return {level:{m:{k:True for k in audit.LEAD} for m in audit.NOMINEES} for level in audit.LEVELS}
    full={'NYU':site(),'MontrealC':site(),'MontrealD':site()}
    full['MontrealD']['98_75'][audit.PRIMARY]['field']=False
    assert audit.decision('drug',full)['primary']
    full['NYU']['98_75'][audit.PRIMARY]['refits_all']=False
    full['NYU']['99_375'][audit.PRIMARY]['refits_all']=False
    verdict=audit.decision('drug',full)
    assert not verdict['primary'] and verdict['secondary'] and not verdict['simultaneous']
    del full['MontrealC']
    with pytest.raises(ValueError):
        audit.decision('drug',full)


def packet(r=3):
    chromosome=np.repeat(['1','2','X','Y'],3)
    p=np.random.default_rng(42).normal(size=(196,len(chromosome),r))
    p[:115]=p[:115,:,:1]
    bank=dict(zip(audit.METHODS,p,strict=True))
    bank['688.zero'][:]=0
    bank['profile_average'][:]=.5*bank['profile_median']+.25*(bank['regional_core']+bank['regional_mixed'])
    for k,v in audit.prior.old.mixtures(bank).items():
        if k in audit.prior.TRIPLES:
            bank[k][:]=v
    return dict(common=np.arange(len(chromosome)),chromosome=chromosome,
                groups=audit.core.profile.split.split_axis(chromosome),labels=audit.METHODS,predictions=p)


def test_wrong_roster_rotation_and_triple_rejected():
    bank=packet()
    chrom=bank['chromosome']
    audit.validate(bank,chrom,3,12,4)
    for r,size,width in [(2,12,4),(3,13,4),(3,12,5)]:
        with pytest.raises(ValueError):
            audit.validate(bank,chrom,r,size,width)
    with pytest.raises(AssertionError):
        audit.validate(dict(bank,labels=bank['labels'][::-1]),chrom,3,12,4)
    with pytest.raises(AssertionError):
        audit.validate(dict(bank,groups=np.roll(bank['groups'],1)),chrom,3,12,4)
    bank['predictions'][185,1,1]+=.0001
    with pytest.raises(AssertionError):
        audit.validate(bank,chrom,3,12,4)


def test_acquisition_gate_and_repetition():
    locks={'812':'prediction','813':'scoring'}
    meta=dict(study=811,synthetic=False,lock='acquisition',locks=locks,
              files={s+'.npz':'pin' for s in audit.SITES['drug']})
    audit.enrolled('drug',meta,'acquisition',locks)
    for changed in [dict(meta,synthetic=True),dict(meta,study=814),dict(meta,lock='other'),
                    dict(meta,locks={}),dict(meta,files={'NYU.npz':'pin'})]:
        with pytest.raises(ValueError):
            audit.enrolled('drug',changed,'acquisition',locks)
    trial={k:{g:{'gain':-1.} for g in audit.TRIGGER} for k in audit.NOMINEES}
    assert not audit.repeat(trial)
    trial[audit.SECONDARY]['refits']['gain']=.00001
    assert audit.repeat(trial)
    with pytest.raises(ValueError):
        audit.judge({'16384':trial})


@pytest.mark.parametrize("rotations",[2,3])
def test_entire_field_all_endpoints_on_invented_counts(tmp_path,rotations):
    bank=packet(rotations)
    raw=np.random.default_rng(13).poisson(1.7,(12,2,2,rotations)).astype(float)
    names,spec,groups=audit.field()
    sample=audit.panel(tmp_path,'trial',bank,raw,.1,names,spec,groups,sizes=(32,64))
    with np.load(tmp_path/'trial.npz') as z:
        assert z['rotation_sums'].shape==(rotations,4,57526)
        y,_=audit.targets(raw,bank['groups'],.1)
        i,j,w=spec[-1]
        mixed=bank['predictions'][i]*w+bank['predictions'][j]*(1-w)
        assert z['points'][-1]==pytest.approx(np.abs(y-mixed).mean())
    pin=audit.write(tmp_path/'sample.json',sample)
    assert audit.receipt(tmp_path/'sample.json',pin)==sample
    if rotations==2:
        for i in (1,2):
            assert sample['omit'+str(i)]==sample['drop'+str(3-i)]
    for endpoint in ['all',*(k+str(j+1) for k in ('omit','drop') for j in range(rotations))]:
        record=sample[endpoint]
        assert list(record['runs']) in (['32'],['32','64'])
        assert set(record['decisions'])==set(audit.LEVELS)
        for k,r in record['runs'].items():
            for m in audit.NOMINEES:
                assert set(audit.METHODS)-{m}<=set(r[m])
                assert len(r[m]['field']['omissions'])==4
                assert r[m]['unrestricted']['draws']==int(k)
            assert all(set(audit.prior.CANDIDATES)-{m}<=set(r[m]) for m in audit.prior.CANDIDATES)


def test_manifest_and_join_reject_drift(tmp_path):
    program=tmp_path/'program.json'
    data=tmp_path/'sample.npz'
    data.write_bytes(b'example')
    audit.write(program,{'sample.npz':audit.sha(data)})
    lock=tmp_path/'frozen.sha256'
    lock.write_text(audit.sha(program)+'  program.json\n')
    assert audit.manifest(tmp_path,tmp_path)==audit.sha(lock)
    data.write_bytes(b'changed')
    with pytest.raises(ValueError):
        audit.manifest(tmp_path,tmp_path)


def test_authenticated_mock_join_and_mismatched_program(tmp_path):
    name='Brown_primary'
    home=tmp_path/name
    home.mkdir()
    forecasts=home/'forecasts.npz'
    forecasts.write_bytes(b'simulated')
    signature=dict(study=812,experiment='state')
    pin=audit.write(home/'issued.json',dict(signature,panel=name,
                    files={'forecasts.npz':audit.sha(forecasts)}))
    top=dict(signature,panels={name:pin},files={name+'/forecasts.npz':audit.sha(forecasts)})
    audit.authenticate(tmp_path,top,signature,[name])
    with pytest.raises(ValueError):
        audit.authenticate(tmp_path,top,dict(signature,experiment='drug'),[name])
    with pytest.raises(ValueError):
        audit.authenticate(tmp_path,top,signature,[name,'Leuven_primary'])
    forecasts.write_bytes(b'different')
    with pytest.raises(ValueError):
        audit.authenticate(tmp_path,top,signature,[name])


def test_simultaneous_diagnostic_not_available_from_one_task():
    assert audit.simultaneous({'state':{'simultaneous':True}}) is None
    assert audit.simultaneous({'state':{'simultaneous':True},'drug':{'simultaneous':False}}) is False
    assert audit.simultaneous({'state':{'simultaneous':True},'drug':{'simultaneous':True}}) is True
