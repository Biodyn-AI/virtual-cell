import numpy as np
from repeat_adipocyte_kalkhof import kinetic_response, recipient_adjusted

def test_constant_transcript_keeps_unit_protein():
    changes=np.zeros((4,2))
    np.testing.assert_allclose(kinetic_response(changes,.25,1),0.)

def test_no_rna_difference_returns_original_per_gene_forecast():
    changes=np.array([[1.,2.],[-1.,.5]])
    protein=np.array([.15,-.34])
    np.testing.assert_allclose(recipient_adjusted(protein,changes,changes,.25,1),protein)

def test_signal_at_day_four_only_has_six_days_to_act():
    changes=np.array([[0.,1.]])
    expected=np.log2(2-np.exp(-.4*6))
    np.testing.assert_allclose(kinetic_response(changes,.4,1),[expected])
