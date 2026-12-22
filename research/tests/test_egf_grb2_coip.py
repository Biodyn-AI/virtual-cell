from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_anti_egfr_capture_counts_bound_adaptor_once_on_each_egfr_dimer():
    from forecast_egf_grb2_coip import capture_weights

    table = [{'': 'EGFR2-GRB2-SOS', 'E1': '2', 'G2': '1', 'SOS':'1'},
             {'': 'EGFR', 'E1': '1', 'G2': '0', 'SOS':'0'}, {'': 'other-receptor-GRB2-SOS', 'E1': '0', 'G2': '1', 'SOS':'1'}]
    assert capture_weights(table) == {'EGFR2-GRB2-SOS': (1., 2., 1.), 'EGFR': (0., 1., 0.),
                                      'other-receptor-GRB2-SOS': (0., 0., 0.)}


def test_fold_requires_every_technical_reference_to_pass_but_induction_lower_bound_survives():
    from score_egf_grb2_coip import summarize_contrast

    partial = [{'fold':None,'lower_display':1.3}, {'fold':3.,'lower_display':1.8}]
    assert summarize_contrast(partial) == {'n':2,'detectable':1,'fold_range':None,'minimum_display_lower':1.3}
    assert summarize_contrast([{'fold':2.,'lower_display':1.4},{'fold':3.,'lower_display':1.2}])['fold_range']==[2.,3.]
