"""Synthetic tests for Study 806 without forecast or target packets."""
import numpy as np
import pytest

from scripts import systems_redistribution_contest as test


def test_nested_roster_retains_exact_prior_order():
    labels=['old'+str(i) for i in range(185)]
    methods=labels+test.TRIPLES+test.EXTRA
    names,spec,bands=test.roster(methods)
    assert len(set(names))==57526
    assert [len(block) for block in bands]==[51245,1677,4604]
    for width,end in [(185,1),(188,2),(196,3)]:
        expected,_=test.build_field(methods[:width])
        assert [names[i] for i in sorted(np.concatenate(bands[:end]))]==expected
    assert [spec[j] for j in bands[0]]==test.build_field(labels)[1]


def fixture():
    rng=np.random.default_rng(42)
    n=21
    methods=['a','b','c','d','e','f']
    names,spec,bands=test.roster(methods,(3,4))
    y=rng.standard_normal((n,3))
    p=rng.standard_normal((6,n,3))
    chrom=np.array(['X','2','1']*7)
    return y,p,chrom,names,spec,bands


def test_full_rotation_losses_match_naive_and_prior_reuse():
    y,p,chrom,names,spec,bands=fixture()
    old=test.rotation_sums(y,p,chrom,spec,bands,[0,1])
    v=test.rotation_sums(y,p,chrom,spec,bands,[2],old)
    assert v.shape==(3,3,len(names))
    for j,(a,b,w) in enumerate(spec):
        errors=np.abs(y-(p[a]*w+p[b]*(1-w)))
        for c,code in enumerate(sorted(set(chrom))):
            np.testing.assert_allclose(v[:,c,j],errors[chrom==code].sum(0))
    packet=test.loss_packet(v,np.unique(chrom),np.full(3,7))
    np.testing.assert_allclose(packet['drop_rotation'][1],v[[0,2]].mean(0).sum(0)/len(y))
    np.testing.assert_allclose(packet['omissions'][1],v[:,[0,2]].mean(0).sum(0)/14)
    np.testing.assert_allclose(packet['points'],v.mean(0).sum(0)/len(y))
    with pytest.raises(ValueError):
        test.rotation_sums(y,p,chrom,spec,bands,[2],old[:,:,:-1])


def test_malformed_prediction_refused():
    y,p,chrom,_,spec,bands=fixture()
    p[3,0,1]=np.inf
    with pytest.raises(ValueError):
        test.rotation_sums(y,p,chrom,spec,bands,[0,1,2])


def test_preexisting_aggregate_checks_every_pair():
    y,p,chrom,names,spec,bands=fixture()
    old=test.rotation_sums(y,p,chrom,spec,bands,[0,1])
    n=np.full(3,7)
    inherited=np.searchsorted(np.sort(np.concatenate(bands[:2])),bands[0])
    pieces=test.loss_packet(old[:,:,inherited],np.unique(chrom),n)
    test.check_previous(pieces,old,inherited,n)
    pieces['sums'][-1,-1]*=1.05
    with pytest.raises(AssertionError):
        test.check_previous(pieces,old,inherited,n)


def test_803_archive_is_rotation_by_method():
    v=np.arange(2*3*8).reshape(2,3,8)
    labels=['old',*test.TRIPLES,'x','y','z','w']
    selected=[2,4,0,3,1,7,5]
    packet=dict(labels=np.array([labels[i] for i in selected]),sums=v.mean(0)[:,selected],
                rotation_errors=v.sum(1)[:,selected]/21)
    test.check_triples(packet,v,labels,np.array([7,7,7]))
    packet['rotation_errors'][1,3]+=.0001
    with pytest.raises(AssertionError):
        test.check_triples(packet,v,labels,np.array([7,7,7]))


def test_every_rival_and_omission_reselected_in_each_nested_field():
    y,p,chrom,names,spec,bands=fixture()
    v=test.rotation_sums(y,p,chrom,spec,bands,[0,1,2])
    n=np.full(3,7)
    candidates=['e','f','a']
    out=test.compare(v.mean(0),n,names,bands,candidates,113)
    w=test.draws_for(len(n),113,689)
    table=w@v.mean(0)/(w@n)[:,None]
    for model,entries in out.items():
        assert set(entries)==set(test.FIELDS)|set(candidates)-{model}
        i=names.index(model)
        for k,r in entries.items():
            ids=([names.index(k)] if k in candidates else
                 [j for j in sorted(np.concatenate(bands[:test.FIELDS.index(k)+1])) if j!=i])
            winners=np.asarray(ids)[table[:,ids].argmin(1)]
            gain=table[:,ids].min(1)-table[:,i]
            assert r['rivals']==len(ids) and r['winner']==names[winners[0]]
            assert r['gain']==pytest.approx(gain[0])
            np.testing.assert_allclose(r['omissions'],gain[1:4],atol=2.e-15)
            if k in test.FIELDS:
                assert r['omit_winner']==[names[i] for i in winners[1:4]]
            np.testing.assert_allclose([r['lower_98_75'],r['upper_98_75']],np.quantile(gain[4:],[.00625,.99375]),atol=2.e-14)
    narrow=test.compare(v[0],n,names,bands,['e','a'],113,single=True)
    assert list(narrow)==['e'] and set(narrow['e'])=={'a','unrestricted'}


def test_cross_band_ties_keep_earliest_label():
    y,p,chrom,names,spec,bands=fixture()
    out=test.compare(np.ones((3,len(names))),np.ones(3),names,bands,['e','f','a'],31)
    for model in out:
        for group in test.FIELDS:
            row=out[model][group]
            assert row['winner']==('b' if model=='a' else 'a') and row['gain']==0.


def test_repeat_and_both_limits_control_panel_passes():
    def row(gain):
        return dict(gain=gain,omissions=[.1,.2],lower_97_5=.1,lower_98_75=-.01)
    report={'a':{'unrestricted':row(.1)},'b':{'unrestricted':row(-.1)}}
    assert test.extend(report)
    with pytest.raises(ValueError):
        test.judge({'16384':report})
    decisions=test.judge({'16384':report,'65536':report})
    assert decisions['97_5']['a']['unrestricted']
    assert not decisions['98_75']['a']['unrestricted']
    assert not decisions['97_5']['b']['unrestricted']
    assert not test.extend({'b':report['b']})


def test_authenticated_release_cannot_cross_panels(tmp_path):
    source=tmp_path/'predictions'
    panels,files={},{}
    identity=dict(study=805,methods=test.EXTRA)
    for key in ('one','two'):
        folder=source/key
        folder.mkdir(parents=True)
        packet=folder/'forecasts.npz'
        packet.write_bytes(key.encode())
        digest=test.sha(packet)
        tag=test.write(folder/'issued.json',dict(identity,key=key,files={'forecasts.npz':digest}))
        panels[key]=tag
        files[key+'/issued.json']=tag
        files[key+'/forecasts.npz']=digest
    note=dict(identity,panels=panels,files=files)
    test.authenticate(source,note,identity,['one','two'])
    with pytest.raises(ValueError):
        test.authenticate(source,note,identity,['one'])
    panels['two']=panels['one']
    with pytest.raises(ValueError):
        test.authenticate(source,note,identity,['one','two'])


def test_validate_submission_on_each_axis():
    stock=dict(common=np.arange(4),groups=np.arange(4),chromosome=np.array(list('1234')))
    current=dict(stock,labels=test.EXTRA,predictions=np.ones((8,4,3)))
    assert test.validate(current,stock,(4,3)).shape==(8,4,3)
    for key in ('common','groups','chromosome','labels'):
        with pytest.raises(AssertionError):
            test.validate(dict(current,**{key:current[key][::-1]}),stock,(4,3))
    with pytest.raises(ValueError):
        test.validate(current,stock,(4,2))


def test_rotation_drops_duplicate_complement_only_when_two():
    indices=test.rotation_indices(2)
    assert indices['single1']==indices['drop2']==(0,)
    assert indices['drop1']==indices['single2']==(1,)
    assert len(set(test.rotation_indices(4).values()))==8
    for name,ids in test.rotation_indices(3).items():
        assert len(ids)==(1 if name.startswith('single') else 2)


def test_complete_nominees_fields_and_direct_counts():
    methods=[test.ANCHOR,*[f'old{i}' for i in range(184)],*test.TRIPLES,*test.EXTRA]
    names,spec,bands=test.roster(methods)
    x=np.random.default_rng(42).random((3,len(spec)))
    n=np.array([8,5,4])
    tables=test.compare(x,n,names,bands,test.CANDIDATES,31)
    for k,row in tables.items():
        assert len(row)==11
        assert row['original']['rivals']==51245-int(k==test.ANCHOR)
        assert row['previous']['rivals']==52922-int(k==test.ANCHOR)
        assert row['unrestricted']['rivals']==57525
        for j in test.CANDIDATES:
            if k!=j:
                assert row[j]['gain']==pytest.approx(-tables[j][k]['gain'])
    single=test.compare(x,n,names,bands,[test.NOM,test.ANCHOR],31,single=True)
    for key in ('unrestricted',test.ANCHOR):
        assert single[test.NOM][key]==tables[test.NOM][key]
