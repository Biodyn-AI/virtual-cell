from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_hgf_availability_transfer import compare

def test_equal_ligand_reference_and_gene_level_wins_use_identical_measurements():
    scores=compare({'a':.3,'b':-.5},{'a':0.,'b':-.4})
    assert scores['n']==2 and scores['wins']==1 and scores['fitted_mae']==pytest.approx(.2)
    assert scores['constant_mae']==pytest.approx(.4)
    with pytest.raises(ValueError):
        compare({'a':.1},{'b':.2})
