from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_single_dose_anchor_and_zero_drug_are_exact():
    from forecast_alpelisib_class_i import activity_at_dose
    assert activity_at_dose(0.,.3)==1.
    assert activity_at_dose(1.,.3)==pytest.approx(.3)
    assert activity_at_dose(10.,.3)<.3<activity_at_dose(.1,.3)
    with pytest.raises(ValueError):
        activity_at_dose(-1.,.3)


def test_wash_clears_free_extracellular_ligands_and_retains_receptor_and_rna():
    from forecast_alpelisib_class_i import washed_state
    from vhcell.signaling import LIGANDS
    import numpy as np
    names=(*LIGANDS,'EE1','m_FOXO3')
    parent=np.arange(1.,len(names)+1)
    revised=washed_state(names,parent)
    assert list(revised[:len(LIGANDS)])==[0.]*len(LIGANDS)
    assert list(revised[-2:])==list(parent[-2:])
    assert parent[0]==1.


def test_salmon_aggregates_fractional_fragment_counts_and_retains_par_identity():
    from score_alpelisib_held_rna import sum_salmon
    rows=[{'Name':name,'TPM':tpm,'NumReads':reads} for name,tpm,reads in [
        ('ENST0001.2|ENSG0001.4|a|b|c|GENE|10|pc|','3','1.5'),
        ('ENST0002.9|ENSG0001.4|a|b|d|GENE|12|pc|','1','2.25'),
        ('ENST0003.9_PAR_Y|ENSG0001.4_PAR_Y|a|b|d|GENE|12|pc|','2','8.5')]]
    genes,transcripts=sum_salmon(rows)
    assert genes=={'ENSG0001':[4.,3.75],'ENSG0001_PAR_Y':[2.,8.5]}
    assert len(transcripts)==3
    with pytest.raises(ValueError):
        sum_salmon([rows[0],rows[0]])


def test_msk_effect_uses_ratio_of_normalized_group_means_and_observed_pairs():
    from score_alpelisib_held_rna import msk_effect
    values=[1,4,9,2,8,8]
    measured=msk_effect(values,[1,2,3,2,2,2])
    from math import log2
    assert measured['pooled']==pytest.approx(log2(1.5))
    assert measured['paired']==pytest.approx([0,1,log2(4/3)])


def test_akt_htfr_is_relative_epitope_amount_with_shared_mono_assignment():
    from score_alpelisib_akt_engagement import motif_response
    relative=motif_response({'certain':2.,'mono':8.},{'certain':4.,'mono':6.})
    assert relative['certain_percent_DMSO']==50.
    assert relative['include_mono_percent_DMSO']==100.


def test_lipid_flux_balance_counts_internal_binding_only_once():
    from score_alpelisib_akt_engagement import net_lipid_flux
    rates={'class_I':2.,'transfer':6.,'turnover':.4,'basal':.1}
    stoichiometry={'class_I':1.,'transfer':0.,'turnover':-2.,'basal':1.}
    flux=net_lipid_flux(rates,stoichiometry,{'class_I'},'basal')
    assert flux==pytest.approx({'class_I_birth':2.,'basal_birth':.1,'other_birth':0.,'loss':.8,'net':1.3})
