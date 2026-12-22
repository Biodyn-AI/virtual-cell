import numpy as np
from repeat_bulk_rna_score import paired_bootstrap


def test_paired_resampling_matches_explicit_gene_sampling_and_keeps_tied_competitor(tmp_path):
    a = np.array([[.1,.1,.4],[.4,.4,.1],[.2,.2,.3]])
    b = a[::-1].copy()
    reports, joint = paired_bootstrap([a,b], ['model','alias','rival'], 0, 128, 641, tmp_path)
    rng = np.random.default_rng(641)
    w = rng.multinomial(3,np.full(3,1/3),size=128)
    expected = []
    for loss, report in zip((a,b), reports, strict=True):
        mae = w @ loss / 3
        gap = mae[:,1:].min(axis=1)-mae[:,0]
        np.testing.assert_allclose(report['reselected_all_95'], np.quantile(gap,[.025,.975]))
        assert report['reselected_all_95'][1] <= 0
        np.testing.assert_allclose(report['methods']['rival']['mae_95'], np.quantile(mae[:,2],[.025,.975]))
        assert report['methods']['alias']['paired_gain_95'] == [0,0]
        expected.append(gap)
    np.testing.assert_allclose(joint['advantage_at_both_sites_95'],np.quantile(np.minimum(*expected),[.025,.975]))
