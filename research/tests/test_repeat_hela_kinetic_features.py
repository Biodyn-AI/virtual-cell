import numpy as np
import pytest
from repeat_hela_kinetic_features import kinetic_feature_control
from repeat_rna_base_washout import predict_decay


def test_both_kinetic_controls_keep_all_raw_measurements():
    rng = np.random.default_rng(59)
    x = rng.uniform(size=(14,61))
    x[:,56:58] -= .5
    parameters = {"calibrated":[.12,1.,.04], "absolute":[1.,1.,.02]}
    for j,key in ((58,"calibrated"),(59,"absolute")):
        x[:,j] = predict_decay(x[:,2],x[:,j-2],6.,*parameters[key])
    drop = kinetic_feature_control(x,parameters,-.8,"drop")
    np.testing.assert_array_equal(drop,np.delete(x,[58,59],axis=1))
    neutral = kinetic_feature_control(x,parameters,-.8,"neutral")
    np.testing.assert_array_equal(neutral[:,:58],x[:,:58])
    np.testing.assert_array_equal(neutral[:,60],x[:,60])
    np.testing.assert_allclose(neutral[:,58],predict_decay(x[:,2],np.zeros(len(x)),6.,*parameters["calibrated"]))
    np.testing.assert_allclose(neutral[:,59],predict_decay(x[:,2],np.full(len(x),-.8),6.,*parameters["absolute"]))
    with pytest.raises(ValueError):
        kinetic_feature_control(x[:, :60],parameters,-.8,"drop")
