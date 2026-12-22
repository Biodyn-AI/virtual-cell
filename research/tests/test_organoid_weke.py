import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from organoid_weke import rank_correlations, weighted_table


def test_minimum_ties_and_alias_averaging_reproduce_pandas_reference():
    genes = ['a', 'A2', 'B', 'C', 'D']
    aliases = pd.DataFrame({'alis': ['A', 'A2', 'B', 'C', 'D'], 'gene_symbol': ['A', 'A', 'B', 'C', 'D']})
    reference = pd.DataFrame({'L1': [1, 2, 2, 4], 'L2': [5, 2, 1, 0]}, index=['A', 'B', 'C', 'D'])
    expression = np.array([[0, 4, 2, 1, 4], [2, 2, 1, 4, 0]])
    found, admitted = rank_correlations(genes, expression, aliases, reference)
    expected = pd.DataFrame([[2,2,1,4],[2,1,4,0]]).T.rank(method='min')
    expected.index = reference.index
    np.testing.assert_allclose(found, [reference.rank(method='min').corrwith(expected[col]) for col in expected])
    assert list(admitted) == ['A', 'B', 'C', 'D']


def test_partial_missing_gene_keeps_all_neighbors_in_weight_denominator():
    matrix = pd.DataFrame([[1,np.nan,0],[0,1,np.nan],[0,0,np.nan]], index=['a','b','c'], columns=['x','y','z'])
    got = weighted_table(matrix, ['a','b'], np.array([.8,.2]), ['x','y','z','unmeasured'])
    np.testing.assert_allclose(got[:3], [.8,.2,0])
    assert np.isnan(got[3])


def test_historical_calibration_uses_one_row_per_patient():
    from organoid_weke_score import calibrated
    q = np.array([[1.,4.], [3.,2.], [6.,2.], [10.,8.]])
    y = np.array([[-2.,0.], [4.,1.]])
    rows = np.array([0,1,2]); donors = np.array(['a','a','b']); units = np.array(['a','b'])
    variants = calibrated(q, rows, donors, units, y)
    np.testing.assert_array_equal(variants['raw'], q)
    # Patient a's input is (2,3) and b's is (6,2). Median residuals are (-3,-2).
    np.testing.assert_array_equal(variants['offset'], q - [3.,2.])
    assert np.isfinite(variants['affine40']).all()


def test_best_competitor_is_reselected_within_bootstrap():
    from organoid_weke_score import paired
    anchor = np.array([1.,1.]); rivals = np.array([[0.,3.], [3.,0.]])
    draws = np.array([[0,0],[1,1],[0,1],[1,0]])
    found = paired(anchor, rivals, draws)
    assert found['gain'] == .5
    assert found['ci95'] == [-1., .5]


def test_restore_resumes_and_checks_exact_published_byte_range(tmp_path,monkeypatch):
    from io import BytesIO
    import hashlib
    import organoid_weke_fetch as fetch
    class Reply(BytesIO):
        status=206
        headers={'ETag':'"frozen"','Content-Range':'bytes 3-5/6'}
    def read(request, timeout):
        assert request.get_header('Range')=='bytes=3-'
        return Reply(b'def')
    monkeypatch.setattr(fetch,'urlopen',read)
    target=tmp_path/'essential.csv'; target.with_suffix('.partial').write_bytes(b'abc')
    fetch.verified_download('https://source.example/essential.csv',target,hashlib.sha256(b'abcdef').hexdigest(),6,etag='"frozen"')
    assert target.read_bytes()==b'abcdef'


def test_mixture_uses_per_gene_training_center_and_preserves_static_levels():
    from organoid_weke_mixture import constituents
    anchor=np.array([[5.,12.],[1.,8.]])
    static=np.array([3.,10.])
    weke=np.array([[-8.,6.],[-12.,2.]])
    center=np.array([-10.,4.])
    values=constituents(anchor,static,weke,center)
    np.testing.assert_array_equal(values['anchored_weke_deviation'],anchor)
    np.testing.assert_array_equal(values['equal_deviation_mixture'],anchor)
    flat=constituents(np.broadcast_to(static,anchor.shape),static,np.broadcast_to(center,anchor.shape),center)
    np.testing.assert_array_equal(flat['equal_deviation_mixture'],np.broadcast_to(static,anchor.shape))


def test_msk_replay_preserves_original_seal_time(tmp_path):
    import json
    from organoid_weke_mixture import publish_msk
    from organoid_trplet import digest
    field=tmp_path/'original.npz';np.savez(field,ids=['a'],forecasts=[.5])
    receipt=tmp_path/'receipt.json'
    prior=dict(utc='original',msk_sha256=digest(field),training_sha256='train',msk_project_sha256='project',msk_native_sha256='native')
    receipt.write_text(json.dumps(prior))
    candidate=tmp_path/'replayed.npz';np.savez(candidate,ids=['a'],forecasts=[.5+1e-12])
    publish_msk(candidate,field,receipt,dict(prior,utc='later',msk_sha256=digest(candidate)))
    assert json.loads(receipt.read_text())==prior
