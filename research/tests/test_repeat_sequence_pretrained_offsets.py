import numpy as np
from scripts.repeat_sequence_pretrained_offsets import compare_modes, chromosome_means

def test_paired_model_selection_changes_on_resampled_chromosomes():
    # The leading direct summary switches between simulated draws.
    means = np.array([[.1,.3,.2,.24],[.4,.15,.25,.23]])
    single, average, best = compare_modes(means)
    np.testing.assert_allclose(single,[[-.1,.06],[.15,-.08]])
    np.testing.assert_allclose(average,[-.02,.035])
    np.testing.assert_allclose(best,[-.1,-.08])

def test_whole_chromosome_bootstrap_preserves_gene_weights_and_missing_blocks():
    genes = np.array([1,1,3]); losses = np.array([[.1,.3],[.3,.1],[.5,.9]])
    weights=np.array([[1,0,1],[0,2,1],[2,1,0]])
    result=chromosome_means(genes,losses,np.array([1,2,3]),weights)
    np.testing.assert_allclose(result,[[.3,1.3/3],[.5,.9],[.2,.2]])
