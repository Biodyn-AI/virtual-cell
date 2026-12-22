from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_flat_rna_nuclear_proxies import own_baseline


def test_birth_and_stock_units_cancel_only_with_positive_initial_pool():
    assert own_baseline([[.01,.02,.03,.04]]) == pytest.approx(np.array([[1.,2.,3.,4.]]))
    with pytest.raises(ValueError):
        own_baseline([[0.,.1,.3,.5]])


def test_fractionated_assay_forecasts_time_matched_reference(monkeypatch,tmp_path):
    from hashlib import sha256
    import forecast_flat_rna_nuclear_proxies as transfer

    source = tmp_path/'model.xml'; source.write_text('fixture')
    monkeypatch.setattr(transfer,'development_targets',lambda:{'AKT2':0.,'CDH1':None})
    def replay(model,genes,series,*,protocol,paired):
        assert model=='fixture' and genes==['AKT2'] and series=='E-MTAB-5370'
        assert protocol==(48,3.12,[0,30]) and paired is True
        return {'all_state_precision':{},'models':{'erk_gene_gain':{'AKT2':{'rna_fold':[1.,1.2]}}}}
    monkeypatch.setattr(transfer,'forecast',replay)
    record = transfer.paired_nuclear(source,sha256(b'fixture').hexdigest())
    assert record['genes']['AKT2']['mature_fold']==[1.,1.2]
    assert record['reference']=='time-matched vehicle'


def test_signed_stock_and_flux_uses_registered_public_assay_clock():
    assert own_baseline([[3.,3.,6.]],minutes=[0,20,60]) == pytest.approx(np.array([[1.,1.,2.]]))
    with pytest.raises(ValueError):
        own_baseline([[3.,3.,6.]],minutes=[0,20,20])
