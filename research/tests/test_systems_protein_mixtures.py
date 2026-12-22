import numpy as np
import torch

from scripts import systems_protein_mixtures as m


def test_transfer_excludes_recipient_and_matches_direct_penalized_solve():
    torch.manual_seed(8)
    a = torch.randn(4,37,8,dtype=torch.float64)
    t = torch.randn(4,19,3,dtype=torch.float64)
    peer = m.regress(a,t,True)
    own = m.regress(a,t,False)
    for i in range(4):
        for other,out,penalty in [(True,peer,4*3/5),(False,own,8.)]:
            subset = (np.arange(4)!=i)==other
            design = a-a[:,:19].mean(1,keepdim=True)
            x = design[subset,:19].numpy().reshape(-1,8)
            y = t[subset].numpy().reshape(-1,3)
            b = np.linalg.lstsq(np.vstack([x,np.sqrt(penalty)*np.eye(8)]),
                                np.vstack([y,np.zeros((8,3))]),rcond=None)[0]
            np.testing.assert_allclose(out[i].numpy(),design[i].numpy()@b,atol=2.e-13)
    t[2] += torch.randn_like(t[2])
    torch.testing.assert_close(peer[2],m.regress(a,t,True)[2])


def test_shift_order_and_stream_are_paired():
    rng = np.random.default_rng(202)
    y = torch.tensor(rng.integers(10,size=(6,768,6)),dtype=torch.float32)
    streams = [np.random.default_rng(75) for _ in m.MODES]
    different = 0
    for _ in range(10):
        shift,natural,permuted = [m.select(y,g,mode) for g,mode in zip(streams,m.MODES,strict=True)]
        for idx in (shift,natural,permuted):
            assert idx.shape==(6,512)
            assert all(len(set(row))==512 and min(row)>=0 and max(row)<768 for row in idx)
        if not np.array_equal(shift,natural):
            different += 1
            assert not np.array_equal(shift,permuted)
        else:
            np.testing.assert_array_equal(shift,permuted)
        assert len({g.random() for g in streams})==1
    assert 0<different<10


def test_visible_and_intermediate_stages_do_not_receive_personal_labels():
    torch.manual_seed(4)
    model = m.Transfer().double()
    z = torch.randn((4,42,25),dtype=torch.float64)
    labels = torch.randint(0,5,(4,16,6)).double()
    lengths = torch.tensor([24,26,25,26])
    first = model(z,labels,lengths)
    labels[0] = labels[0].roll(2,0)
    z[0,40:] += 3.
    second = model(z,labels,lengths)
    for j in (0,1):
        torch.testing.assert_close(first[j][0,:24],second[j][0,:24])
    assert not torch.allclose(first[-1][0,:24],second[-1][0,:24])
    for out in first:
        for i,n in enumerate(lengths):
            torch.testing.assert_close(out[i,:n].mean(0),torch.full((6,),.5,dtype=torch.double))


def test_short_fit_runs_and_repeats():
    x,y,rng = np.ones((24,256,5),int),np.ones((24,256,6),int),np.random.default_rng(1)
    bank = (rng.integers(10,size=x.shape),rng.integers(12,size=y.shape),
            [(np.arange(8),np.ones(8)/8,np.arange(24).reshape(8,3))])
    first = m.fit(bank,5964,'shift',3)[1]
    second = m.fit(bank,5964,'shift',3)[1]
    assert first.shape==(3,3) and np.isfinite(first).all()
    np.testing.assert_array_equal(first,second)
