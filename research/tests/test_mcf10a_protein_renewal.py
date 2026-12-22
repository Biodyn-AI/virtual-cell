"""A balanced protein observer must integrate the declared native synthesis and carry preparation state."""
from types import SimpleNamespace
import numpy as np
import pytest

from vhcell.protein_renewal import project_renewal


def test_constant_birth_step_and_preparation_carry():
    state = lambda seconds: np.array([3.,2.])
    rates = [('G','A',3600.),('G','B',7200.)]
    laws = {'G':{'kappa':1.,'Km':2.,'source_volume_L':1.,'mRNA':'m_G'}}
    seconds = np.array([0.,900.,3600.])
    signal = SimpleNamespace(sol=state)
    # Source flux is 1.5 nmol/sec, twice the basal reference of 0.75 nmol/sec.
    observed = project_renewal(signal,('m_G','EIF4E'),laws,rates,{'G':0.75},np.ones(2),seconds)
    for i,(_,_,half) in enumerate(rates):
        np.testing.assert_allclose(observed[i], 2.-np.exp(-np.log(2.)*seconds/half),rtol=1e-9)
    carried = project_renewal(signal,('m_G','EIF4E'),laws,rates,{'G':0.75},observed[:,-1],[0.,3600.])
    np.testing.assert_allclose(carried[:,-1], [1.75,1.5],rtol=1e-9)
    with pytest.raises(ValueError):
        project_renewal(signal,('m_G','EIF4E'),laws,rates,{'G':0.},np.ones(2),seconds)


def test_transformed_half_times_must_match_by_unique_accession_for_all_rows():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from audit_protein_renewal_reference import compare_blocks
    dual=[('P1',1.,4.),('P2',3.,7.)]
    assert compare_blocks(dual,[('P2',7.),('P1',4.)])=={'matched_accessions':2,'A_exact':0,'B_exact':2}
    for invalid in ([('P1',4.)],[('P1',4.),('P1',7.)],[('P1',4.),('P2',6.)]):
        with pytest.raises(ValueError):
            compare_blocks(dual,invalid)
