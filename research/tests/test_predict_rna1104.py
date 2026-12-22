import numpy as np
import pytest
from scripts.predict_rna1104 import parse, forecast
from scripts.mask1092 import infer, kernel_fit


@pytest.mark.parametrize('bad', ['null','[]','{}','{"x":0,"x":1}','{"x":true}','{"x":null}','{"x":NaN}'])
def test_non_numeric_missing_or_repeated_symbol(bad):
    with pytest.raises(ValueError):
        parse(bad)


def test_same_fixed_output_and_input_order(tmp_path):
    rng = np.random.default_rng(1104)
    a = rng.normal(size=(30,7))
    b = rng.normal(size=(30,7))
    coeff,size,scale = kernel_fit(a,b)
    model = tmp_path/'sample.npz'
    np.savez(model, visible=list('ABCDEFG'),hidden=list('JKLMNOP'),a=a,b=b,
             basis=rng.normal(size=(14,24)),coeff=coeff,size=size,scale=scale)
    original = parse('{"A":0, "C":-0.2,"B":0.7}')
    w = np.array([0.,0.,0.,0.,1.,0.])
    outputs = forecast(model, original, w)
    assert outputs==forecast(model, dict(reversed(list(original.items()))), w)
    assert outputs['observed']==3
    assert outputs['fixed']==infer(model,original)
    np.testing.assert_allclose(list(outputs['transfer'].values()),np.mean(list(original.values())))
    with pytest.raises(ValueError):
        forecast(model,{'J':2.},w)
