"""Synthetic sparse count files with intentionally unreadable masked values."""
import gzip

import numpy as np
import pytest

from scripts import repeat_matrix_projection as projection


HEADER = b'%%MatrixMarket matrix coordinate integer general\n'


def fixture(tmp_path,body,header=HEADER):
    path = tmp_path/'sparse.mtx.gz'
    path.write_bytes(gzip.compress(header+body))
    return path


def test_unsorted_projection_does_not_interpret_other_values(tmp_path,monkeypatch):
    # Force reads to split records. The query has reversed, noncontiguous indices.
    monkeypatch.setattr(projection,'BLOCK_SIZE',11)
    path = fixture(tmp_path,b'% provenance\r\n\n5\t6 8\r\n'
                   b'5 4 2147483647\r\n  1 4 ?\n5 5 nan\n1 4 -8\n'
                   b'3 2 0\n% next\n2 6 1.1\n3 4 +006\n5 2 9',
                   HEADER.upper().replace(b' ',b'\t'))
    values = projection.project(path,(5,6),[4,2,1],np.array([3,1,0]))
    assert values.dtype==np.int32
    np.testing.assert_array_equal(values,[[2147483647,6,0],[9,0,0],[0,0,0]])
    assert projection.project(path,(5,6),[],[0,2]).shape==(2,0)
    assert projection.project(str(path),(5,6),[2],[]).shape==(0,1)


def test_random_sparse_matrix_matches_requested_dense_slice(tmp_path):
    rng = np.random.default_rng(42)
    matrix = rng.integers(0,31,size=(43,109),dtype=np.int32)
    matrix[rng.random(matrix.shape)<.8] = 0
    coordinates = rng.permutation(np.argwhere(matrix>0))
    header = f'43 109 {len(coordinates)}\n'
    rows = ''.join(f'{i+1} {j+1} {matrix[i,j]}\n' for i,j in coordinates)
    path = fixture(tmp_path,(header+rows).encode())
    i,j = rng.choice(43,18,replace=False),rng.choice(109,86,replace=False)
    np.testing.assert_array_equal(projection.project(path,matrix.shape,i,j),matrix[np.ix_(i,j)].T)
    empty = fixture(tmp_path,b'43 109 0')
    assert not projection.project(empty,matrix.shape,i,j).any()


@pytest.mark.parametrize('bad',[b'-1',b'3.5',b'3.0',b'1e3',b'1_0',b'2147483648',b'92233720368547758079999',
                                b'NaN',b'',b'1 2',b'3x',b'++2',b'3\0x'])
def test_bad_selected_values_fail(tmp_path,bad):
    path = fixture(tmp_path,b'2 3 1\n2 2 '+bad+b'\n')
    with pytest.raises(ValueError):
        projection.project(path,(2,3),[1],[1])


@pytest.mark.parametrize('body',[b'',b'2 3',b'3 2 0',b'2 3 -1',b'2 3 1.0',b'2 3 0 extra',b'2 3 1',
                                 b'2 3 0\n1 1 1',b'2 3 1\n1 1',b'2 3 1\n1 1 2 3',
                                 b'2 3 1\n0 2 x',b'2 3 1\n3 2 x',b'2 3 1\n2 4 x',b'2 3 1\n2 0 x',
                                 b'2 3 1\n1.0 2 x',b'2 3 1\n1 missing x',b'2 3 1\n1 2x 4'])
def test_invalid_coordinates_or_length_fail_even_if_not_requested(tmp_path,body):
    with pytest.raises(ValueError):
        projection.project(fixture(tmp_path,body),(2,3),[1],[1])


def test_duplicate_explicit_zero_across_blocks_and_bad_headers(tmp_path,monkeypatch):
    monkeypatch.setattr(projection,'BLOCK_SIZE',4)
    path = fixture(tmp_path,b'2 3 2\n2 2 0\n2 2 8\n')
    with pytest.raises(ValueError,match='uplicate'):
        projection.project(path,(2,3),[1],[1])
    for key in [b'%%MatrixMarket',b' matrix ',b'coordinate',b'integer',b'general']:
        with pytest.raises(ValueError):
            projection.project(fixture(tmp_path,b'2 3 0',HEADER.replace(key,b' bad ')),(2,3),[],[])
    path.write_bytes(HEADER+b'2 3 0')
    with pytest.raises(ValueError):
        projection.project(path,(2,3),[],[])
    path = fixture(tmp_path,b'2 3 1\n1 1 5\n')
    path.write_bytes(path.read_bytes()[:-3])
    with pytest.raises(ValueError):
        projection.project(path,(2,3),[],[])


@pytest.mark.parametrize('bad',[[0,0],[-1],[3],[0.],[[1]],[True],['2'],0])
def test_bad_request_rejected(tmp_path,bad):
    path = fixture(tmp_path,b'3 3 0')
    for args in ((bad,[0]),([0],bad)):
        with pytest.raises(ValueError):
            projection.project(path,(3,3),*args)
    with pytest.raises(ValueError):
        projection.project(path,bad,[0],[0])


def test_compiled_path_and_compiler_free_fallback_agree(tmp_path,monkeypatch):
    path = fixture(tmp_path,b'3 3 6\n3 2 7\n1 2 masked\n2 1 -2.0\n2 3 0\n2 2 15\n3 3 2\n')
    compiled = projection._parser()
    if projection.shutil.which('cc'):
        assert compiled is not None
    fast = projection.project(path,(3,3),[2,1],[1,2])
    monkeypatch.setattr(projection,'_parser',lambda:None)
    np.testing.assert_array_equal(projection.project(path,(3,3),[2,1],[1,2]),fast)
    with pytest.raises(ValueError,match='Duplicate'):
        projection.project(fixture(tmp_path,b'3 3 2\n2 1 0\n2 1 3'),(3,3),[1],[0])


@pytest.mark.parametrize('bad',[b'2 2 3.2',b'1 2 2 1',b'1 2 \r\n',b'+ 2 2',b'2 2 +',
                                b'2 2 -0',b'1 2x 4',b'1 22222222222222222222 9'])
def test_bad_row_cannot_cross_newline(tmp_path,bad):
    path = fixture(tmp_path,b'2 2 2\n'+bad+b'\n2 1 1\n')
    with pytest.raises(ValueError):
        projection.project(path,(2,2),[1],[1])


REAL = HEADER.replace(b'integer',b'real')


@pytest.mark.parametrize('fallback',[False,True])
def test_real_header_exact_integral_projection(tmp_path,monkeypatch,fallback):
    if fallback:
        monkeypatch.setattr(projection,'_parser',lambda:None)
    monkeypatch.setattr(projection,'BLOCK_SIZE',9)
    path = fixture(tmp_path,b'4 4 10\n1 1 1.0\n1 2 1e1\n2 1 +2.147483647E+9\n'
                   b'2 2 2147483647000000000000000e-15\n3 1 .030e2\n3 2 001.\n'
                   b'2 4 masked\n3 3 1.000000000000000000001\n4 1 -42\n1 4 nan',
                   REAL.upper())
    actual = projection.project(path,(4,4),[2,0,1],[1,0])
    assert actual.dtype==np.int32
    np.testing.assert_array_equal(actual,[[1,10,2147483647],[3,1,2147483647]])
    path = fixture(tmp_path,b'1 1 2\n1 1 +0.00e99\n1 1 2.0',REAL)
    with pytest.raises(ValueError,match='uplicate'):
        projection.project(path,(1,1),[0],[0])


@pytest.mark.parametrize('fallback',[False,True])
def test_real_header_rejects_fractional_and_invalid_values(tmp_path,monkeypatch,fallback):
    if fallback:
        monkeypatch.setattr(projection,'_parser',lambda:None)
    for token in (b'1.000000000000000000001',b'0.999999999999999999999',b'1e-999999',
                  b'1e999999',b'2147483648.0',b'2147483647.000000000001',b'123.0001',
                  b'-1.0',b'1e-1',b'1_0',b'nan',b'+Inf',b'1e',b'.',b'1.0\0',b'1.5 0'):
        path = fixture(tmp_path,b'1 1 1\n1 1 '+token,REAL)
        with pytest.raises(ValueError):
            projection.project(path,(1,1),[0],[0])
    for body in (b'1.0 1 1\n1 1 2.',b'1 1 1\n1 1.0 2.'):
        with pytest.raises(ValueError):
            projection.project(fixture(tmp_path,body,REAL),(1,1),[0],[0])
