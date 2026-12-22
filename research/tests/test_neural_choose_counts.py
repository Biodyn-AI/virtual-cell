from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csc_matrix

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_choose_counts import group_profiles


def test_sparse_normalization_uses_all_genes_and_preserves_gene_and_group_axes():
    raw=np.array([[1,0,9],[2,4,0],[1,1,1]])
    means,n=group_profiles(csc_matrix(raw),np.array([2,0]),np.array([2,0,1]),np.array([0,1,0]),53912.,chunk_size=2)
    per_cell=np.log1p(raw*53912./raw.sum(0))[np.array([2,0])].T
    np.testing.assert_array_equal(n,[2,1])
    np.testing.assert_allclose(means,[(per_cell[2]+per_cell[1])/2,per_cell[0]],atol=1e-12)


def test_duplicate_cell_fails_instead_of_double_counting():
    import pytest
    with pytest.raises(ValueError,match='Duplicate'):
        group_profiles(csc_matrix(np.eye(3)),np.arange(2),np.array([0,0]),np.array([0,1]),1.)


def test_induction_joins_exact_transcriptome_library_and_rejects_mixed_labels():
    from neural_choose_counts import induction_labels
    import pytest
    def sample(assay, status, material='transcriptome'):
        return {'Assay Name':assay, 'Characteristics[stimulus]':status,
                'Characteristics[sample information]':material}
    induced=sample('sc_b1_137116_137116_S10','induced eCas9, 4OHT treatment')
    decoy=sample('sc_b1_1371160_S1','uninduced eCas9')
    assert induction_labels([induced,decoy],{'137116'})=={'137116':'on'}
    with pytest.raises(ValueError,match='Ambiguous'):
        induction_labels([induced,sample('x_137116_S2','uninduced eCas9')],{'137116'})
