"""Canonical MCF10A RNA profile export, protocol scope and finite-ledger checks."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
pytest.importorskip('libsbml')

# Independent fingerprints of the previously frozen candidate forecasts.
DIGESTS = {
    'selected': 'b4a85772d72180a4caf36ab51e6f798c11c9faa7c037d57d36d11c51c9625cef',
    'pooled': 'bfd8474dc13a940a6c2316c02542f0febda3ba2845e52ee077bca10cc55154ad',
    'gene-specific': '7c1bb5e3572a199f2bf036e08594868beee75a6ab4b589bf1a371c146a5441c6',
    'mixed': 'c66cd795f8ada715c3719935ddecfe90727364fee1c170b005e3b13697c46950',
}


@pytest.mark.parametrize('profile', DIGESTS)
def test_primary_export_matches_prior_forecast(profile,tmp_path):
    if not (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').is_file():
        pytest.skip('Full model stored on server')
    exported = tmp_path/'profile.xml'
    cli = 'simulate_dusp6_feedback.py' if profile == 'gene-specific' else 'simulate_mcf10a.py'
    subprocess.run([sys.executable,str(ROOT/'scripts'/cli),'--export-sbml',str(exported),
                    '--rna-regulation',profile],check=True)
    assert sha256(exported.read_bytes()).hexdigest() == DIGESTS[profile]


@pytest.mark.parametrize('options',[['--ligand','HGF','--dose-nm','1','--minutes','0,30'],
                                    ['--expression-variant','native'],['--protein-scenario','high_translation']])
def test_research_options_require_frozen_egf_background(options,tmp_path):
    output = tmp_path/'out.json'
    proc = subprocess.run([sys.executable,str(ROOT/'scripts/simulate_mcf10a.py'),
                           '--rna-regulation','pooled','--output',str(output),*options],
                          capture_output=True,text=True)
    assert proc.returncode != 0 and 'frozen EGF' in proc.stderr
    assert not output.exists()


def test_research_funding_checks_candidate_and_base():
    from fit_erk_rna_response import background
    from simulate_ieg_translation_metabolism import funding_inputs, load_reference_ledger
    from vhcell.broad_rna_promoters import build_broad_rna_sbml
    import json
    import libsbml
    if not (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').is_file():
        pytest.skip('Full model stored on server')
    parent = background()
    params = json.loads((ROOT/'results/broad_rna_promoter_fit.json').read_bytes())['parameters']
    pooled,_ = build_broad_rna_sbml(parent,params['foxo_odds'],params['inducible_fraction'])
    ledger,_ = load_reference_ledger()
    assert funding_inputs(pooled,ledger,reference_sbml=parent)[0] == ledger['translation_reactions']
    with pytest.raises(ValueError,match='reference|ledger'):
        funding_inputs(pooled,ledger,reference_sbml=pooled)
    document = libsbml.readSBMLFromString(pooled)
    document.getModel().getParameter('k102_2').setValue(42.)
    with pytest.raises(ValueError,match='translation'):
        funding_inputs(libsbml.writeSBMLToString(document),ledger,reference_sbml=parent)


def test_integrated_chain_cost_recovers_meter_and_ntp():
    import numpy as np
    from audit_rna_profile_funding import check_chain_balance
    names = ['NTP','PPi_accounting','FOS_meter']
    births = {'FOS':np.array([0.,0.001,0.002])}
    costs = {'FOS':{'per_chain':{'ATP_to_AMP':3,'GTP_to_GDP':4}}}
    # Volume is one litre. Start from 0.1 M, with no GDP-to-GTP regeneration.
    stocks = np.array([[0.1,0.096,0.092],[0.,0.003,0.006],[0.,0.001,0.002]])
    assert max(check_chain_balance(stocks,names,births,costs,1.).values()) < 1e-12
    stocks[0,2] += 0.001
    with pytest.raises(ValueError,match='NTP'):
        check_chain_balance(stocks,names,births,costs,1.)


@pytest.mark.parametrize('extra,expected',[([],None),(['--rna-genes','SPRY2'],{'SPRY2'}),
                                        (['--translation-load','three-genes'],None)])
def test_research_output_exposes_panel_and_respects_subset(extra,expected,tmp_path,monkeypatch):
    import json
    import simulate_dusp6_feedback as cli
    from vhcell.broad_rna_promoters import PANEL
    if not (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').is_file():
        pytest.skip('Full model stored on server')
    out = tmp_path/'out.json'
    monkeypatch.setattr(sys,'argv',['simulate_mcf10a.py','--output',str(out),'--rna-regulation','pooled',*extra])
    def capture_options(source,variant,settings,**options):
        return {'requested': options['requested_rna']}
    monkeypatch.setattr(cli,'run',capture_options)
    cli.main(select_egf_profile=True)
    emitted = json.loads(out.read_bytes())
    panel = set(PANEL)
    if '--translation-load' in extra:
        panel.update(('DUSP6','FOS','MYC'))
    assert set(emitted['requested'].split(',')) == (panel if expected is None else expected)
    assert emitted['rna_regulation']['status']=='research'
