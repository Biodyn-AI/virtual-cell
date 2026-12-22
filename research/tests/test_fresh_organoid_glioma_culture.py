import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_glioma_culture import exon_union_length, normalized_abundance


def test_union_of_overlapping_exons_with_inclusive_coordinates():
    assert exon_union_length([(102,111),(106,131),(150,150),(102,111)])==31


def test_length_and_library_normalization_precede_replicate_mean():
    values=normalized_abundance(np.array([[100,100],[200,0]]),np.array([100,200]))
    np.testing.assert_allclose(values,[[500000,1000000],[500000,0]])
    with pytest.raises(ValueError):normalized_abundance(np.ones((2,2)),np.array([1,0]))
