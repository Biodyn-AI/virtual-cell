"""933. Independent comparison membership, matching and neural algebra."""
import numpy as np
import pandas as pd
import torch

from scripts import systems_growth_contextual as train
from scripts import systems_growth_contextual_score as scorer
from scripts import systems_growth_contextual_verify as audit


def test_complete_field():
    labels=[str(i) for i in range(300)]+scorer.src.NAMES
    names,ix=scorer.old.mix(labels)
    keys,members=audit.v.field(labels)
    assert names==keys
    for a,b in zip(audit.groups(members),scorer.groups(ix).values(),strict=True):
        np.testing.assert_array_equal(a,b)


def test_literal_attention_and_simple_pool():
    torch.manual_seed(933)
    x,z = torch.randn(10,91),torch.randn(10,60,15)
    n = torch.tensor([2,4,0,5,60,11,45,19,3,1])
    for plain in [True,False]:
        net=train.Pool(plain)
        weights={k:t.numpy() for k,t in net.state_dict().items()}
        expected=train.infer(net,x,z,n,not plain)
        actual,_=audit.calculate(x.numpy(),z.numpy(),n.numpy(),weights,plain,not plain)
        np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-6)


def test_independent_inputs():
    rng=np.random.default_rng(375)
    rows=pd.DataFrame(dict(pair=['AB']*8,first=list('ABAAABAB'),second=list('BABB BABA'.replace(' ','')),
                           dose_a=[1.,2.,1.,1.,3.,2.,1.,2.],dose_b=[2.,1.,2.,2.,2.,1.,2.,1.],
                           line=list('AABCEDGF')))
    cols=[k+str(j) for k in 'ab' for j in range(3)]
    rows[cols]=rng.normal(size=(8,6))
    raw=rows[cols].to_numpy().reshape(8,2,3)
    fits=np.sort(rng.normal(size=(8,3)),axis=1)
    y=rng.normal(size=5)
    start=rng.normal(size=3)
    extra,context,n=train.block(rows,raw,y,fits,start)
    check=audit.verify_table(rows[:5].assign(response=y),rows[5:],fits,start,extra,context,n)
    assert check['supported']==3
