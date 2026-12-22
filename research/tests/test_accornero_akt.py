"""Use the hydrophobic-motif epitope and preserve the ambiguity of free monophospho AKT."""
from pathlib import Path
import sys
from math import log2
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_accornero_akt import occupancy_bounds, verify_akt_reactions


def test_shared_and_independent_free_site_bounds():
    hgf={'certain':[2.,4.],'ambiguous':[1.,1.],'total':[10.,10.]}
    egf={'certain':[2.,2.],'ambiguous':[1.,2.],'total':[10.,10.]}
    result=occupancy_bounds(hgf,egf)
    assert result['certain_only']==[0.,1.]
    assert result['include_free_mono'][1]==pytest.approx(log2(1.25))
    assert result['shared_assignment_bounds'][1]==pytest.approx([log2(1.25),1.])
    assert result['separate_assignment_bounds'][1]==pytest.approx([0.,log2(2.5)])
    with pytest.raises(ValueError,match='occupancy'):
        occupancy_bounds({'certain':[3.],'ambiguous':[1.],'total':[3.]},
                         {'certain':[1.],'ambiguous':[0.],'total':[2.]})


def test_source_graph_assigns_pdk1_and_mtorc2_and_rejects_changed_kinase():
    edges={'vP116':{'PIP3_AKT_PIP3_PDK1':-1,'PIP3_PDK1':1,'PIP3_pAKT':1},
           'vP120':{'PIP3_pAKT_mTORC2':-1,'mTORC2':1,'PIP3_ppAKT':1},
           'vP178':{'ppAKT':-1,'pAKT':1},'vP179':{'pAKT':-1,'AKT':1}}
    verify_akt_reactions(edges)
    changed={**edges,'vP120':{**edges['vP120'],'PDK1':1}}
    with pytest.raises(ValueError,match='vP120'):
        verify_akt_reactions(changed)


def test_epitope_interval_gap_preserves_each_clock():
    from score_accornero_akt import interval_errors
    scored=interval_errors({10:0.7,30:-0.3,60:1.5},{10:[0.6,0.8],30:[-0.1,0.5],60:[0.4,1.]})
    assert scored['inside']==1
    assert scored['by_minute']==pytest.approx({10:0.,30:0.2,60:0.5})
