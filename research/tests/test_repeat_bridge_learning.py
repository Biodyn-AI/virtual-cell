import numpy as np
import pytest
import torch

from scripts import repeat_bridge_learning as bridge


def test_references_and_queries_come_from_disjoint_cells_and_helpers():
    panels = {f'lab{n//4}-{n}': np.column_stack((np.full(310, n), np.arange(310),
                                                    np.zeros((310, 11)))) for n in range(8)}
    sample = bridge.Sampler(panels).draw(16)
    assert sample.shape == (16, 256, 13)
    for packet in sample:
        personal = packet[list(range(16)) + list(range(128, 256))]
        assert len(set(personal[:, 0].tolist())) == 1
        assert len(set(personal[:, 1].tolist())) == 144
        assert packet[:, 0].unique().numel() == 3
        assert (packet[16:72, 0] == packet[16, 0]).all()
        assert (packet[72:128, 0] == packet[72, 0]).all()
        assert (packet[:, 0] // 4 == packet[0, 0] // 4).all()
    with pytest.raises(ValueError):
        bridge.Sampler({'site-1': panels['lab0-0'], 'site-2': panels['lab0-1']})


def test_same_start_and_permutation_invariance_within_roles():
    torch.manual_seed(12)
    blind = bridge.network(False)
    informed = bridge.network(True)
    informed.base.project.original.load_state_dict(blind.base.project.state_dict())
    informed.base.blocks.load_state_dict(blind.base.blocks.state_dict())
    informed.base.output.load_state_dict(blind.base.output.state_dict())
    ref = torch.randint(0, 32, (1, 128, 13)).float()
    q = torch.randint(0, 30, (1, 48, 7)).float()
    with torch.no_grad():
        torch.testing.assert_close(informed(ref, q), blind(ref, q), atol=0, rtol=0)
        informed.base.project.extra.weight.normal_(std=.03)
        output = informed(ref, q)
        reverse = torch.cat((ref[:, :16].flip(1), ref[:, 16:].flip(1)), 1)
        torch.testing.assert_close(output, informed(reverse, q.flip(1)).flip(1), atol=3e-6, rtol=3e-5)
        assert not torch.allclose(output, informed(ref.roll(16, 1), q))
        assert output.shape == (1, 48, 6, 64)
        with pytest.raises(ValueError):
            informed(ref[:, :16], q)


def test_one_update_from_shared_parent():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    panels = {f'lab-{i}': rng.poisson(1, (320, 13)) for i in range(3)}
    trained = bridge.train(panels, bridge.network(False), 'stable', steps=1, batch=2)
    assert list(trained) == ['blind', 'informed']
    for k, net in trained.items():
        assert all(w.isfinite().all() for w in net.values())
        bridge.network(k == 'informed').load_state_dict(net)
    assert trained['informed']['base.project.extra.weight'].abs().sum() > 0
