import numpy as np
from scripts.systems_protein_cd8_resume import scalar


def test_identical_settings_and_chunks():
    class Fake:
        def fit(self,x,y):
            assert x.shape==(400,18) and len(y)==400
        def predict(self,q,output_type):
            assert output_type=='mean' and len(q)<=512
            return q[:,0]
    rng=np.random.default_rng(42)
    q=rng.random((1207,18))
    np.testing.assert_array_equal(scalar(Fake(),rng.random((400,18)),rng.random(400),q),q[:,0])
