import numpy as np
import torch

from scripts import systems_division_population as p
from scripts import systems_division_population_verify as check


def test_replay_shared_cells_and_singleton():
    torch.manual_seed(404)
    net = p.Population()
    seq = torch.randn(7,16,7)
    static = torch.randn(7,16)
    frame = torch.tensor([0,0,1,1,1,1,2])
    weights = {k:v.double().numpy() for k,v in net.state_dict().items()}
    for mode in p.DESIGNS:
        expected = net(seq,static,frame,3,mode).detach().numpy()
        replay = check.forward(seq.numpy(),static.numpy(),[2,4,1],weights,mode)
        np.testing.assert_allclose(replay,expected,rtol=0.,atol=2.e-7)
