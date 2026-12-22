"""Long-horizon reference checks require matched finite arms at the actual assay times."""
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
pytest.importorskip('libsbml')
from audit_ieg_translation_48h import score_ratios, verify_ntp_source


def test_metabolite_ratio_needs_matched_endpoints():
    observations = {'ATP':{'24':{'observed_log2':1.},'48':{'observed_log2':0.}}}
    score = score_ratios({'24':{'ATP':0.004},'48':{'ATP':0.003}}, {'24':{'ATP':0.002}}, observations)
    assert list(score)==['24']
    assert score['24']['points']['ATP']['predicted_ratio']==pytest.approx(2.)
    assert score['24']['mean_absolute_log2_error']==0.


def test_ntp_balance_depends_on_zero_regeneration():
    from vhcell import glycolysis_minute_reference_v1 as core
    parameters = core.nominal_parameters()
    verify_ntp_source(parameters)
    parameters['NDPK_Vmax'] = 0.1
    with pytest.raises(ValueError):
        verify_ntp_source(parameters)


@pytest.mark.parametrize('profile,options', [('nominal_EGF', []), ('PKM2_EGF',['--with-pkm2-regulation'])])
def test_canonical_48h_output_matches_hillis_forecast(tmp_path, profile, options):
    import json
    import subprocess
    import numpy as np
    if not (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').exists():
        pytest.skip('Pinned signaling and glycolysis data live on the server')
    target = tmp_path/'finite48.json'
    subprocess.run([sys.executable,str(ROOT/'scripts/simulate_mcf10a.py'),'--translation-load','three-genes',
                    *options,'--minutes','0,1440,2880','--output',str(target)],check=True)
    report = json.loads(target.read_bytes())
    reference = json.loads((ROOT/'results/myc_only_finite_translation_48h.json').read_bytes())
    if options:
        assert report['treated_PKM2_capacity_fraction']==reference['PKM2_fraction']
    for name, case in zip((profile,'vehicle'),report['cases']):
        stocks = reference['scenarios'][name]['matched_stocks_M']
        for index,hour in enumerate(('24','48'),1):
            for metabolite,expected in stocks[hour].items():
                j = report['metabolic_state_names'].index(metabolite)
                np.testing.assert_allclose(case['metabolic_states'][index][j],expected,rtol=1e-7,atol=1e-12)
