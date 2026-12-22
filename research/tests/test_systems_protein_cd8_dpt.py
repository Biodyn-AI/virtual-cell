import numpy as np
from scripts.systems_protein_cd8_dpt import dpt


def test_full_reference_one_member():
    class Fake:
        def fit(self,x,y):
            assert x.shape==(200,18) and len(y)==200
        def predict(self,q,**kw):
            assert kw==dict(n_ensembles=1,context_size=200,batch_size=4096,seed=42,output_type='mean')
            return q[:,0]
    rng=np.random.default_rng(42)
    q=rng.random((58,18))
    np.testing.assert_array_equal(dpt(Fake(),rng.random((200,18)),rng.random(200),q),q[:,0])
