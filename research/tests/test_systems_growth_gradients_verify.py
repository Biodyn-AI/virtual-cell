"""1012. Validate the independent replay on finite synthetic arrays."""
import numpy as np
import torch
from test_systems_growth_calibration import earlier
from scripts import systems_growth_gradients as m
from scripts import systems_growth_gradients_score as score
from scripts import systems_growth_gradients_verify as verify


def test_replay_checkpoints_without_torch(tmp_path):
    torch.manual_seed(310)
    model = m.Surface()
    path = tmp_path/'network.npz'
    np.savez(path,**{k:v.numpy() for k,v in model.state_dict().items()})
    model.double()
    x = [torch.randn(*dims,dtype=torch.double) for dims in [(32,96),(32,9,12),(32,12,2)]]
    with torch.no_grad():
        u,e = model(*x)
    check = verify.network(path,*[a.numpy() for a in x])
    np.testing.assert_allclose(check,np.column_stack([u,e]),atol=2.e-15)
    np.testing.assert_allclose(verify.solve(check),m.reconstruct(u.numpy(),e.numpy()),atol=2.e-15)


def test_histogram_tree_traversal(tmp_path):
    rng = np.random.default_rng(515)
    x = [rng.normal(size=(512,4)).astype(np.float32)]
    w = rng.random(500)
    w /= w.sum()
    z = rng.normal(size=(500,9))
    expected = m.tree(tmp_path,x,z,w)
    np.testing.assert_allclose(verify.trees(tmp_path/'trees.npz',x[0][500:]),expected)


def test_all_members_and_sets():
    old = m.prior.src
    labels = earlier()+old.prior.src.prior.src.prior.src.NAMES+old.prior.src.prior.src.NAMES+old.prior.src.NAMES+old.NAMES+m.NAMES
    names,ix,groups = score.field(labels)
    titles,members,sets = verify.registry(labels)
    assert names==titles and list(groups)==verify.KEYS
    assert members==[tuple(sorted(set(r))) for r in ix]
    for k,j in zip(groups,sets,strict=True):
        np.testing.assert_array_equal(np.sort(groups[k]),np.sort(j))
