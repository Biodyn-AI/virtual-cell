"""Normal-entry-point contract for the MYC-calibrated finite translation option."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT/'scripts/simulate_mcf10a.py'
pytest.importorskip('libsbml')


@pytest.mark.parametrize('options', [
    ['--ligand','HGF'], ['--dose-nm','3.12'], ['--minutes','0,2881'],
    ['--deprivation-minutes','20'], ['--dose-nm','1.00','--with-pkm2-regulation'],
    ['--protein-scenario','high_translation'], ['--expression-variant','revised'],
])
def test_unsupported_three_gene_protocol_explains_the_verified_scope(tmp_path, options):
    out = tmp_path/'invalid.json'
    run = subprocess.run([sys.executable, str(CLI), '--translation-load', 'three-genes',
                          '--output',str(out), *options],capture_output=True,text=True)
    assert run.returncode != 0 and '1.56 nM EGF' in run.stderr and '2880' in run.stderr
    assert not out.exists()


def test_main_simulator_matches_independent_path_including_meters(tmp_path):
    if not (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').is_file():
        pytest.skip('Integration requires the pinned remote model')
    target = tmp_path/'normal.json'
    subprocess.run([sys.executable, str(CLI), '--translation-load', 'three-genes',
                    '--minutes','0,11.5,15,40,90,180,300','--output',str(target)], check=True)
    report = json.loads(target.read_bytes())
    benchmark = json.loads((ROOT/'results/myc_only_finite_translation_metabolism.json').read_bytes())
    assert report['expression_variant']=='myc_only'
    assert report['metabolic_state_names']==benchmark['names']
    assert report['metabolic_times_minutes']==[0.,11.5,15.,40.,90.,180.,300.]
    select = [report['metabolic_times_minutes'].index(t) for t in benchmark['minutes']]
    for case,label in zip(report['cases'],['EGF','vehicle']):
        assert set(case['RNA'])==set(case['total_protein'])=={'DUSP6','FOS','MYC'}
        expected = np.asarray(benchmark['arms'][label]['loads']['three_genes']['tight_states'])
        observed = np.asarray(case['metabolic_states']).T
        np.testing.assert_allclose(observed[:28,select],expected[:28],rtol=1e-6,atol=1e-12)
        np.testing.assert_allclose(observed[28:,select],expected[28:],rtol=1e-6,atol=1e-30)
        for g,j in [('DUSP6',28),('FOS',29),('MYC',30)]:
            reference = benchmark['MANE_Select'][g]
            costs = case['translation_demand'][g]
            np.testing.assert_allclose(costs['ATP_to_AMP_mol'], observed[j]*reference['residues'], rtol=1e-14)
            np.testing.assert_allclose(costs['GTP_to_GDP_mol'], observed[j]*2*(reference['residues']-1), rtol=1e-14)


def test_finite_reporter_selection_respects_explicit_subsets():
    sys.path.insert(0,str(ROOT/'scripts'))
    from simulate_dusp6_feedback import finite_protein_selection
    assert finite_protein_selection(None) == ('FOS,MYC',True)
    assert finite_protein_selection('MYC') == ('MYC',False)
    assert finite_protein_selection('DUSP6') == (None, True)
    assert finite_protein_selection('DUSP6,FOS,MYC') == ('FOS,MYC',True)
    for bad in ['DUSP6,DUSP6','FOS,X','']:
        with pytest.raises(ValueError):
            finite_protein_selection(bad)


def test_short_custom_grid_stops_projection_at_requested_horizon():
    from types import SimpleNamespace
    sys.path.insert(0,str(ROOT/'scripts'))
    from simulate_ieg_translation_metabolism import funding_simulation
    from simulate_ieg_translation_metabolism import energy
    baseline = ROOT/energy.RAW
    if not baseline.is_file():
        pytest.skip('Verified finite baseline is stored on the server')
    with np.load(baseline, allow_pickle=False) as raw:
        initial = raw['fine_baseline_states'][:,-1]
    def source_state(seconds):
        assert 0. <= seconds <= 120
        return np.array([10.,0.001,0.001,0.001])
    genes = ('DUSP6','FOS','MYC')
    laws = {g:{'mRNA':'m_'+g,'reaction':g,'kappa':0.01,'Km':100.,'source_volume_L':5.25e-12} for g in genes}
    states,_ = funding_simulation(SimpleNamespace(sol=source_state), ['EIF4E',*['m_'+g for g in genes]],
                                  laws,dict(zip(genes,[381,380,454])),initial,'tight',True,minutes=[0.,0.75,2.])
    assert states.shape == (31,3)
    expected = 0.01*0.001*(10/110)*5.25e-21*np.array([0.,45.,120.])
    for meter in states[28:]:
        np.testing.assert_allclose(meter,expected,rtol=1e-9,atol=1e-35)
