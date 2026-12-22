import numpy as np

from repeat_rna_nested_depth_comparison import compare


def test_cross_depth_uses_the_same_measured_genes_for_all_four_scores(tmp_path):
    roots = {}
    for name,ids,counts,values in [
        ('initial', ['B','A'], [(0,0),(2,4)], [.7,.4]),
        ('deeper', ['C','A','B'], [(1,4),(1,4),(3,4)], [.9,.3,.2]),
    ]:
        root = tmp_path/name
        (root/'held').mkdir(parents=True)
        methods = ['carry','physical','ridge_residual','ridge_direct']
        np.savez(root/'issued.npz', ids=ids, names=methods, values=np.tile(values,(4,1)).T)
        np.savez(root/'held/counts.npz', genes=ids[::-1], counts=np.array(counts[::-1])[:,None,:],
                 chrom=[1 if gene=='A' else 2 for gene in ids[::-1]])
        roots[name] = root
    report = compare(roots)
    assert (report['common_eligible'],report['measured_both']) == (2,1)
    np.testing.assert_allclose([r['physical'] for r in report['scores'].values()], [.1,.15,.2,.05])

