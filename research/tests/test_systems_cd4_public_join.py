import numpy as np
import pytest
from scripts import systems_cd4_public_join as assembly
from scripts import systems_cd4_public as p


def test_project_by_person_and_no_cross_person_tie_effect():
    rng=np.random.default_rng(42)
    raw=rng.normal(.5,.4,(123,2))
    ref=rng.poisson(1.2,(2,128))
    ref[0]=0
    ends=np.array([45,123])
    out=assembly.transforms(raw,ends,ref)
    assert out.shape==(123,6)
    for segment in np.split(out,ends[:-1]):
        np.testing.assert_allclose(segment.mean(0),.5,atol=2.e-13)
    np.testing.assert_allclose(out[:45,[2,5]],.5,atol=2.e-13)
    changed=raw.copy()
    changed[:45]+=rng.normal(size=(45,2))
    np.testing.assert_array_equal(out[45:],assembly.transforms(changed,ends,ref)[45:])
    np.testing.assert_allclose(out[:45,:3],p.inputs.public_variants(raw[:45,0],ref[0]),atol=2.e-13)
    with pytest.raises(ValueError):
        assembly.transforms(raw,ends-1,ref)
    with pytest.raises(ValueError):
        assembly.transforms(raw[:,0:1],ends,ref)


def fake_site(root,site,lock,mismatch=False):
    rng=np.random.default_rng(245)
    ids=np.arange(503)
    ends=np.array([246,503])
    ref=np.arange(256).reshape(2,128)+1000
    x=rng.poisson(1.5,(2,128,6))
    y=rng.poisson(.9,(2,128))
    q=[rng.poisson(.5,(n,6)) for n in (246,257)]
    pins=[]
    for i,kind in enumerate(p.MODELS):
        prefix=root/'estimates'/(site+'_'+kind)
        packet=prefix.with_suffix('.npz')
        np.savez(packet,raw=rng.random(503),ids=ids[::-1] if i and mismatch else ids,
                 ends=ends,reference_ids=ref)
        info=dict(study=895,site=site,engine=kind,lock=lock,file=p.inputs.sha(packet),
                  source=p.inputs.PIN,marker=p.inputs.INPUT,ensembles=8,peak=100,
                  started=7.,completed=8.)
        pins.append(p.inputs.write(prefix.with_suffix('.json'),info))
    return pins,(x,y,q,ids,ends,np.full(503,.5),ref)


def setup_site(tmp_path,monkeypatch,mismatch=False):
    for name in ('estimates','predictions'):
        (tmp_path/name).mkdir()
    lock='a'*64
    monkeypatch.setattr(p,'ROOT',tmp_path)
    monkeypatch.setattr(p,'authenticate',lambda *args:None)
    pins,packet=fake_site(tmp_path,'Miami',lock,mismatch)
    monkeypatch.setattr(p.inputs,'cohort',lambda site:packet)
    return lock,pins


def test_reject_shifted_query_and_invalid_hash(tmp_path,monkeypatch):
    lock,pins=setup_site(tmp_path,monkeypatch,True)
    with pytest.raises((ValueError,AssertionError)):
        assembly.site('Miami',lock,'b'*64,pins)
    with pytest.raises(ValueError):
        assembly.site('Miami',lock,'b'*64,['0'*64,pins[1]])
    with pytest.raises(ValueError):
        assembly.site('Miami',lock,'b'*64,pins[:1])
    assert not list((tmp_path/'predictions').iterdir())


def test_complete_synthetic_packet_and_tamper(tmp_path,monkeypatch):
    lock,pins=setup_site(tmp_path,monkeypatch)
    dest=tmp_path/'predictions'
    join='b'*64
    pin=assembly.site('Miami',lock,join,pins)
    row=p.inputs.read(dest/'Miami.json',pin)
    assert row['methods']==p.METHODS
    assert row['source_receipts']==dict(zip(p.MODELS,pins))
    path=dest/'Miami.npz'
    with np.load(p.inputs.checked(path,row['file'])) as f:
        assert set(f.files)=={'ids','ends','raw','pred'}
        assert f['raw'].shape==(503,2)
        assert f['pred'].shape==(503,6)
    with pytest.raises(ValueError):
        assembly.issue(lock,join,[pin])
    with path.open('ab') as f:
        f.write(b'0')
    with pytest.raises(ValueError):
        assembly.validate('Miami',lock,join,pin)
