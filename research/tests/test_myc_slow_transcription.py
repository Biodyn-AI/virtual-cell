import math
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
pytest.importorskip('libsbml')
from vhcell.myc_slow_transcription import apply_slow_myc_sbml


def test_effective_filter_and_native_myc_modulation_in_compiled_sbml():
    import roadrunner
    from simulate_myc_protein_kinetics import selected_model
    if not (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').is_file():
        pytest.skip('Source on compute host')
    model=selected_model()
    raw=roadrunner.RoadRunner(model)
    rr=roadrunner.RoadRunner(apply_slow_myc_sbml(model,6.,.8))
    assert rr.model.getNumFloatingSpecies()==raw.model.getNumFloatingSpecies()+2
    assert rr['vTC100']==pytest.approx(raw['vTC100'],rel=1e-13,abs=0)
    rr['[dusp6_inducible_activity]']=.7
    rr['[myc_delay_1]']=.2
    rr['[myc_delay_2]']=.5
    assert rr['vTC100']/raw['vTC100']==pytest.approx(1.4)
    for i,target in [(1,.7-.2),(2,.2-.5)]:
        assert (rr[f'myc_delay_birth_{i}']-rr[f'myc_delay_loss_{i}'])/rr['Cytoplasm']==pytest.approx(target/(6*3600))


def test_delay_parameters_have_the_registered_domains():
    for tau,g in [(0.,1.),(math.inf,1.),(6.,-1.),(6.,math.nan)]:
        with pytest.raises(ValueError):apply_slow_myc_sbml('invalid',tau,g)
