"""Exercise export, default reporters, finite chemistry and source identities."""
from hashlib import sha256
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
pytest.importorskip('libsbml')

from fit_flat_rna_promoters import development_targets
from fit_erk_rna_response import background
from native_rna_coverage import read
from simulate_ieg_translation_metabolism import funding_inputs, load_reference_ledger
from vhcell.broad_rna_promoters import PANEL
from vhcell.e2f_cycle_promoters import TARGETS
from vhcell.rna_regulation_profiles import PROFILE_DIGESTS, build_research_profile

@pytest.mark.parametrize('profile,arm',[('flat90','flat90_shrunk'),('flat90-full','flat90_full'),
                                         ('flat90-transient','flat90_transient'),
                                         ('flat90-erk-attenuated','flat90_erk_attenuated')])
def test_new_research_profiles_preserve_ledger_and_registered_export(profile,arm,tmp_path,monkeypatch):
    import simulate_dusp6_feedback as cli
    assert profile in PROFILE_DIGESTS
    if not (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').is_file():
        pytest.skip('Full source model stored on server')
    fit = read(ROOT/'results'/(arm+'_fit.json.gz'))
    source = background()
    sbml,evidence = build_research_profile(source,profile,ROOT/'results')
    assert sha256(sbml.encode()).hexdigest() == fit['sbml_sha256'] == PROFILE_DIGESTS[profile]
    assert set(evidence['additional_rna_genes']) == set(development_targets()) | set(TARGETS)
    assert evidence['quarantined_rna'] == fit['quarantined']
    ledger, _ = load_reference_ledger()
    assert funding_inputs(sbml,ledger,reference_sbml=source)[0] == ledger['translation_reactions']

    dest = tmp_path/'report.json'
    monkeypatch.setattr(sys, 'argv', ['simulate_mcf10a.py','--output',str(dest),'--rna-regulation',profile])
    def check_readouts(source,variant,settings,**options):
        assert set(options['requested_rna'].split(',')) == set(development_targets()) | set(TARGETS) | set(PANEL)
        return {'sbml_sha256':sha256(variant.encode()).hexdigest()}
    monkeypatch.setattr(cli,'run',check_readouts)
    cli.main(select_egf_profile=True)
    assert read(dest)['sbml_sha256'] == PROFILE_DIGESTS[profile]
