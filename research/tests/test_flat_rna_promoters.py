from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
pytest.importorskip('libsbml')
from fit_flat_rna_promoters import bounded_gain, development_targets
from forecast_combined_cell_cycle import combined_model
from vhcell.flat_rna_promoters import PARENT_SHA, apply_flat_promoters, constitutive_rates, gain_id


@pytest.mark.skipif(not (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').is_file(),
                    reason='Full source model stored on server')
def test_full_parent_revision_and_quarantine():
    import libsbml
    parent, _ = combined_model()
    targets = development_targets()
    assert sha256(parent.encode()).hexdigest() == PARENT_SHA
    assert len(targets) == 90 and targets['CDH1'] is None
    gains = {gene: (0 if gene == 'CDH1' else -1.5) for gene in targets}
    rates = constitutive_rates(parent, targets)
    revised = libsbml.readSBMLFromString(apply_flat_promoters(parent, gains)).getModel()
    native = libsbml.readSBMLFromString(parent).getModel()
    assert revised.getNumSpecies() == native.getNumSpecies()
    assert revised.getNumReactions() == native.getNumReactions()
    for gene, (reaction, birth, loss) in rates.items():
        assert min(birth, loss) > 0
        formula = libsbml.formulaToL3String(revised.getReaction(reaction).getKineticLaw().getMath())
        if gene == 'CDH1':
            assert formula == libsbml.formulaToL3String(native.getReaction(reaction).getKineticLaw().getMath())
        else:
            assert 'exp(' in formula and 'ag_'+gene in formula
            assert revised.getParameter(gain_id(gene)).getValue() == -1.5
    with pytest.raises(ValueError):
        apply_flat_promoters(parent, dict(gains, CDH1=.1))
    with pytest.raises(ValueError):
        apply_flat_promoters(parent, dict(gains, CDC20=np.inf))


def test_bounded_gain_recovers_analytic_birth_law():
    # With half the prepared RNA remaining, one unit of unregulated births
    # survives. The treated activity is 1, and the control activity is 0.
    initial = .5
    births = np.array([.25, .75])
    treated = (births, np.ones(2))
    control = (births, np.zeros(2))
    for gain in (-2.5, 0, 1.2):
        observed = np.log2((initial+np.exp(gain))/(initial+1))
        estimate = bounded_gain(observed, initial, treated, control)
        assert estimate == pytest.approx(gain, abs=1e-8)
    assert bounded_gain(99., initial, treated, control) == 8.


def test_assay_divisor_and_grid_use_matching_times():
    from forecast_flat_rna_promoters import assay_folds
    minutes = [0,20,40,60]
    egf = np.array([[10,15,20,30], [5,4,3,2.]], float)
    pbs = np.array([[10,9,8,7], [5,5,5,5.]], float)
    assert np.allclose(assay_folds(egf,pbs,minutes,[0,40]), [[1,2.5],[1,.6]])
    assert np.allclose(assay_folds(egf,None,minutes,[0,20,60]), [[1,1.5,3],[1,.8,.4]])
    with pytest.raises(ValueError):
        assay_folds(egf,np.zeros_like(pbs),minutes,[0,20])


def test_group_error_includes_correct_native_rows():
    from audit_flat_rna_development import group_errors
    predictions = {'shrunk':{'A':.75,'B':-.25,'CDH1':0.},
                   'parent':{'A':0.,'B':0.,'CDH1':0.}}
    observed = {'A':1.,'B':-.5,'CDH1':10.}
    errors = group_errors(['A','B'],observed,predictions)
    assert errors == {'genes':['A','B'],'n':2,'constant_mae':.75,'model_mae':{'shrunk':.25,'parent':.75}}


def test_development_ablation_zeros_only_chosen_registered_pathway():
    from audit_flat_rna_feedback import GROUPS, mask_group
    gains = dict.fromkeys(development_targets(),1.)
    gains['CDH1'] = 0.
    revised = mask_group(gains,'translation_initiation')
    assert set(g for g in gains if gains[g] != revised[g]) == {'EIF4E','EIF4EBP1'}
    assert all(gains[g] == 1. and revised[g] == 0. for g in GROUPS['translation_initiation'])


def test_attenuation_requires_every_development_guard_and_prefers_largest_factor():
    from fit_flat_rna_feedback_attenuation import choose_factor
    def row(factor,dusp=3.17,low=.04,genes=.1,others=.8):
        return dict(factor=factor,dusp6_log2=dusp,minimum_upstream_abs_log2=low,new_rna_mae=genes,other_rna_mae=others)
    records = [row(0),row(.125),row(.25),row(.375,4.),row(.5,low=0.),row(.75,genes=.9),row(1.,others=2.)]
    assert choose_factor(records,3.175,.424,1.015) == .25
    assert choose_factor([row(0),row(.5,4.)],3.175,.424,1.015) is None


def test_amit_attenuation_protocol_exports_positive_rows_and_honors_quarantine():
    from forecast_flat_rna_attenuation import pack_forecast
    genes = development_targets()
    fit = dict(sbml_sha256='sbml',chosen_factor=1/16)
    curves = {g:{'rna_fold':[1.]*7} for g in genes}
    simulation = dict(series='GSE6784',rna_minutes=[0,20,40,60,120,240,480],deprivation_hours=24,bolus_nM=3.12,
                      sbml_sha256='sbml',all_state_precision={'EGF':.1},models={'erk_gene_gain':curves})
    frozen = pack_forecast(simulation,fit,'fit')
    assert frozen['reference']=='own T0' and set(frozen['models']['flat90_erk_attenuated'])==set(genes)
    with pytest.raises(ValueError):
        pack_forecast(dict(simulation,bolus_nM=1.56),fit,'fit')


def test_collateral_clock_subset_preserves_missing_rows_and_uses_own_control():
    from audit_flat_rna_collateral import panel_statistics
    models = {'parent':{'X':{'rna_fold':[1.,1.5,2.]},'Y':{'rna_fold':[1.,1.,1.]}},
              'refined':{'X':{'rna_fold':[1.,2.,4.]},'Y':{'rna_fold':[1.,1.,1.]}}}
    obs = {'X':[0.,2.], 'Y':[0.,None]}
    score = panel_statistics(['X','Y'],[0,40],[0,20,40],models,obs)
    assert score['genes']==['X'] and score['excluded']==['Y']
    assert score['mae']=={'parent':1.,'refined':0.,'no_change':2.}
