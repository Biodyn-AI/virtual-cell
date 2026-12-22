from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from vhcell.broad_rna_promoters import rest_preserving_rates, build_broad_rna_sbml, FOXO_GENES, ATTENUATED_GENES

ROOT = Path(__file__).resolve().parents[1]


def test_resting_birth_and_foxo_odds_identity():
    leak, capacity, occupancy = 0.002, 0.1, 0.0005
    for mode, grid in [('foxo', [1.,4.,16.,64.]), ('attenuation',[0.,.0625,.25,1.])]:
        for factor in grid:
            basal, inducible = rest_preserving_rates(leak, capacity, occupancy, mode, factor)
            assert basal >= 0 and inducible >= 0
            assert basal + inducible*occupancy == pytest.approx(leak+capacity*occupancy)
            if mode == 'foxo':
                assert inducible*occupancy/basal == pytest.approx(factor*capacity*occupancy/leak)
            else:
                assert inducible == pytest.approx(factor*capacity)
            if factor==1:
                assert (basal,inducible)==(leak,capacity)


@pytest.mark.parametrize('args', [(0.,.1,.2,'foxo',3), (.2,.1,-.1,'foxo',4),
                                   (.2,.1,.3,'attenuation',2),(.2,.1,.3,'bad',1),
                                   (.1,.1,.5,'foxo',float('nan'))])
def test_excludes_missing_rest_basal_and_invalid_factors(args):
    with pytest.raises(ValueError):
        rest_preserving_rates(*args)


def test_serialized_variant_preserves_every_initial_rate_and_prior_laws():
    pytest.importorskip('libsbml')
    rr = pytest.importorskip('roadrunner')
    from vhcell.dusp6_feedback import build_feedback_sbml
    from vhcell.ieg_variants import apply_expression_revision
    from vhcell.dusp6_memory import Dusp6Memory
    import json
    source = ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
    if not source.is_file():
        pytest.skip('Pinned model on compute server')
    fits = ROOT/'results'
    base = build_feedback_sbml(source.read_text(),Dusp6Memory(**json.loads((fits/'dusp6_memory_candidate.json').read_bytes())['parameters']))
    base, _ = apply_expression_revision(base,'myc_only',fits)
    assert sha256(base.encode()).hexdigest() == 'b4a85772d72180a4caf36ab51e6f798c11c9faa7c037d57d36d11c51c9625cef'
    same, detail = build_broad_rna_sbml(base,1.,1.)
    assert same==base and len(detail)==14
    revised, edits = build_broad_rna_sbml(base,16.,.25)
    a,b=rr.RoadRunner(base),rr.RoadRunner(revised)
    assert set(edits)==set(FOXO_GENES)|set(ATTENUATED_GENES)
    assert len(b.model.getFloatingSpeciesIds())==1197
    np.testing.assert_allclose(b.model.getReactionRates(),a.model.getReactionRates(),rtol=1e-13,atol=1.e-25)
    for gene,v in edits.items():
        for n,c in zip(v['parameter_ids'],v['revised']):
            assert b[n]==pytest.approx(c)
    with pytest.raises(ValueError):
        build_broad_rna_sbml(revised,4.,.25)
