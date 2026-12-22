"""Issue safeguards and synthetic end-to-end trials for the acute transfer."""
from pathlib import Path
import numpy as np
from scipy import sparse
import pytest
from scripts import systems_catalyst_issue as s
from vhcell.systems_catalyst import forecasts, TIME, SOURCE


def fixture():
    rng = np.random.default_rng(42)
    graph = dict(accession=np.array([f'p{k}' for k in range(60)]),
                 residue=np.tile(list('STY'),20),position=np.arange(1,61),substrate_gene=np.arange(60))
    z = rng.normal(0.,.20,size=(8,60))
    z[:,56:] = np.nan
    z[1,2:4] = np.nan
    return graph,dict(**graph,minutes=SOURCE,log2fc=z,valid=np.isfinite(z),complete=np.isfinite(z).all(0))


def test_source_alignment_shape_and_coverage():
    graph,record = fixture()
    z = s.checked(record,graph)
    assert np.isfinite(z).any(0).sum()==56
    for changes in (dict(minutes=SOURCE[::-1]),dict(residue=record['residue'][::-1]),
                    dict(valid=record['valid'][::-1]),dict(complete=np.ones(60,bool)),
                    dict(log2fc=np.zeros((8,59)))):
        with pytest.raises(ValueError):
            s.checked(dict(record,**changes),graph)
    z[:,10:]=np.nan
    with pytest.raises(ValueError):
        s.checked(dict(record,log2fc=z,valid=np.isfinite(z),complete=np.isfinite(z).all(0)),graph)


def test_all_modes_and_exact_addition_over_complete_and_unobserved_sites():
    graph,record = fixture()
    m = 60
    w = sparse.csr_matrix((np.full(m,.5),(np.arange(m),np.arange(m)%7)),shape=(m,7))
    base = np.broadcast_to(TIME[:,None]*.001,(len(TIME),m))
    bank,parts,enzymes,checks = forecasts(record['log2fc'],graph['substrate_gene'],
        graph['residue'],w,w*.1,base,base*2)
    assert len(bank)==26 and list(bank)[0]=='catalyst'
    assert all(v.shape==base.shape and not v[0].any() and np.isfinite(v).all() for v in bank.values())
    assert checks['precision']['difference']<1.e-5 and enzymes.shape==(len(TIME),7)
    np.testing.assert_allclose(bank['catalyst'],sum(parts.values())+bank['mixed_native'],atol=1.e-9)
    assert not np.allclose(bank['without_enzyme'][:,56:],bank['catalyst'][:,56:])


def test_sensor_boundary_and_parent_controls():
    old = np.arange(10,dtype=float).reshape(5,2)
    native = s.extend(old)
    np.testing.assert_array_equal(native[:-1],old)
    np.testing.assert_array_equal(native[-1],old[-1])
    accepted = Path('/Volumes/EXTERNAL_USB/a/issued/prior.npz')
    guard = s.parent.audit([accepted])
    guard('open',(str(accepted),'r',0))
    with pytest.raises(PermissionError):
        guard('open',('/Volumes/EXTERNAL_USB/a/score_only/observed.npz','r',0))
