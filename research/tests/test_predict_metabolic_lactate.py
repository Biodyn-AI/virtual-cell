from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from predict_metabolic_lactate import predict


def test_secretion_honours_query_normalizer_and_carbons():
    fit={'historical_yield':1.3,'breast_share':.1}
    np.testing.assert_allclose(predict(fit,'secretion',{'glucose_uptake':[1,4]}),[1.3,5.2])
    np.testing.assert_allclose(predict(fit,'glutamine24',{'malate_24h':[[0,0,0,0,100]]}),[[.9,0,0,.1]])
    with pytest.raises(ValueError):predict(fit,'secretion',{'glucose_uptake':[-1.]})
