from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_pol2_transient_promoters import transient_increment


def test_half_shrinkage_respects_existing_bounds_and_each_clock():
    x = np.array([1.,.5])
    y = np.array([1.2,.6])
    assert transient_increment(0.,x,np.zeros(2),[y]*14) == pytest.approx(.6)
    assert transient_increment(3.9,x,np.zeros(2),[y]*14) == pytest.approx(.1)
    assert transient_increment(0.,x,np.zeros(2),[y]*13+[np.array([1.,-.1])]) == 0.
    assert transient_increment(0.,x,np.zeros(2),[.001*y]*14) == 0.
    assert transient_increment(-4.,x,np.zeros(2),[-y]*14) == 0.


def test_cli_rebuilds_the_registered_occupancy_model(tmp_path,monkeypatch):
    import hashlib
    import simulate_dusp6_feedback as cli
    expected = '84f4dbff7108e536a7533016a9db8369a673fc3b218a394f72f9fb915a1ed216'
    target = tmp_path/'model.xml'
    monkeypatch.setattr(sys,'argv',['simulate_mcf10a.py','--rna-regulation','flat90-pol2','--export-sbml',str(target)])
    cli.main(select_egf_profile=True)
    assert hashlib.sha256(target.read_bytes()).hexdigest()==expected
