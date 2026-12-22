import numpy as np
import torch

from scripts import systems_division_attention as m
from scripts import systems_division_attention_verify as checker


def test_replay_when_inputs_span_singletons_and_permuted_peers():
    torch.manual_seed(7)
    model = m.Model()
    with torch.no_grad():
        model.readout.weight.uniform_(-.3,.3)
    weights = {k:v.numpy() for k,v in model.state_dict().items()}
    seq,static,base = torch.randn(6,16,7),torch.randn(6,16),torch.randn(6)
    group = torch.tensor([0,1,1,1,2,2])
    ix = torch.tensor([0,3,1,2,5,4])
    for key in m.DESIGNS:
        main,rot = checker.forward(seq.numpy(),static.numpy(),base.numpy(),[1,3,2],weights,key)
        for actual,index in [(main,None),(rot,ix)]:
            pred = model(seq,static,base,group,3,key,index).detach().numpy()
            np.testing.assert_allclose(actual,pred,atol=1.e-6,rtol=0.)


def test_sampling_is_reproducible_in_both_pilots():
    for sizes in ([36,1650,42],[72,3300,84]):
        groups = [range(i) for i in sizes]
        np.testing.assert_array_equal(checker.schedule(sizes,2001),m.pop.schedule(groups,2001,720))
