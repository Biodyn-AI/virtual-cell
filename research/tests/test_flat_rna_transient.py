from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
pytest.importorskip('libsbml')
from fit_flat_rna_transient import conditional_gains, log2_at, quadrature_grid


def test_transient_gain_sign_recovery_and_missing_curve_fallback():
    # No RNA survival contribution in this manufactured endpoint. Fast and
    # slow are equal at 24h, so the matched anchor identifies the slow coefficient.
    class Endpoint:
        def __init__(self, slow, transient):
            self.initial = 0.
            self.births = np.array([1.])
            self.slow = np.array([slow])
            self.transient = np.array([transient])
    late = (Endpoint(1.,0.),Endpoint(0.,0.))
    early = [(Endpoint(.1,1.), 1.)]
    target = log2_at(.2,-.4,*late)
    train = [log2_at(.2,-.4,*early[0])]
    slow,fast = conditional_gains(target,late,train,early)
    assert slow == pytest.approx(.2)
    assert fast == pytest.approx(-.4,abs=.006)
    assert conditional_gains(target,late,None,early) == pytest.approx((.2,0.))


def test_quadrature_integrates_over_each_observation_time():
    for minute in [20,40,1440]:
        seconds,weights = quadrature_grid(minute)
        assert min(seconds)>0 and max(seconds)<minute*60
        assert weights.sum() == pytest.approx(minute*60)
        assert np.dot(seconds,weights) == pytest.approx((minute*60)**2/2)


@pytest.mark.skipif(not (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').is_file(),
                    reason='Full source model stored on server')
def test_transient_law_retains_quarantined_source_and_existing_states():
    import libsbml
    from forecast_combined_cell_cycle import combined_model
    from fit_flat_rna_promoters import development_targets
    from vhcell.flat_rna_promoters import apply_flat_promoters, constitutive_rates
    parent,_ = combined_model()
    slow = dict.fromkeys(development_targets(),0.)
    fast = dict(slow, CDC20=-.5)
    revised = libsbml.readSBMLFromString(apply_flat_promoters(parent,slow,transient=fast))
    model = revised.getModel()
    ids = constitutive_rates(parent,slow)
    law = libsbml.formulaToL3String(model.getReaction(ids['CDC20'][0]).getKineticLaw().getMath())
    assert 'dusp6_inducible_activity - cycle_delayed_growth_activity' in law
    assert model.getParameter('flat_transient_gain_CDC20').getValue() == -.5
    assert not model.getParameter('flat_transient_gain_CDH1')
    with pytest.raises(ValueError):
        apply_flat_promoters(parent,slow,transient=dict(fast,CDH1=.1))


def test_refinement_writer_keeps_first_stage_reference_intact(tmp_path):
    from forecast_flat_rna_promoters import PROTOCOLS, publish_refinement
    from fit_flat_rna_transient import ARM
    genes = ['CDH1','CDC20']
    reports = {series:{'all_state_precision':{'EGF':.1},'genes':{g:{'rna_fold':[1.]*len(p[2])} for g in genes}}
               for series,p in PROTOCOLS.items()}
    record = {'arm':ARM,'forecasts':reports,'panel_sha256':'panel','fit_sha256':'fit','sbml_sha256':'sbml'}
    publish_refinement(record,tmp_path)
    from native_rna_coverage import read
    for series in PROTOCOLS:
        r = read(tmp_path/('flat90_'+series.lower()+'_refinement.json.gz'))
        assert set(r['models']) == {ARM} and r['series'] == series
        assert r['reference'] == ('time-matched PBS' if PROTOCOLS[series][3] else 'own T0')
        assert not (tmp_path/('flat90_'+series.lower()+'_forecast.json.gz')).exists()
