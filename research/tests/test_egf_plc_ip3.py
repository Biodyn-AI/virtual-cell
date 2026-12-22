from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_blank_corrected_radioactivity_never_invents_fold_from_background():
    from score_egf_plc_ip3 import isotope_contrast
    positive = isotope_contrast([120., 110.], [90., 100.], 80.)
    assert positive['corrected_fold'] == pytest.approx(35 / 15)
    assert isotope_contrast([80., 70.], [82., 70.], 80.)['corrected_fold'] is None
    assert isotope_contrast([80., 70.], [82., 70.], 80.)['raw_fold'] > 0


def test_egf_bound_reaction_excludes_hrg_cells_with_unoccupied_egfr_and_met():
    from forecast_egf_plc_ip3 import is_egf_bound
    assert is_egf_bound('pEE1HE3_PLCg_PIP2')
    assert not is_egf_bound('pE1HE3_PLCg_PIP2')
    assert not is_egf_bound('pHE3Ev3_PLCg_PIP2')
    assert not is_egf_bound('pHGF_Met_Met_PLCg_PIP2')


def test_gene_dependence_measures_error_difference_in_the_same_two_endpoint_study():
    from review_egf_plc_rna_dependence import gene_errors
    row = gene_errors([1.,-1.], {'native':[.8,-.9], 'withdrawn':[.1,-.3]})
    assert row['native_mae']==pytest.approx(.15)
    assert row['withdrawn_minus_native_mae']==pytest.approx(.65)
    assert row['wins_against_constant']=={'native':2,'withdrawn':2}
