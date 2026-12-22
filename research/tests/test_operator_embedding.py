"""Exact operator/lift tests on tiny fixtures only; no real models or LP."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix, issparse

from vhcell.operator_embedding import OperatorEmbedding


def fixture(sparse=False):
    old = np.array([[1., -2.], [0., 3.]])
    # Rows B,new,A; columns new,v,u. New columns may affect every row.
    new = np.array([[7., 3., 0.], [8., 0., 0.], [9., -2., 1.]])
    if sparse: old, new = csr_matrix(old), csr_matrix(new)
    return [old, np.array([[0., 5.], [-3., 4.]]), ("A", "B"), ("u", "v"),
            new, np.array([[-1., 1.], [-3., 4.], [0., 5.]]), ("B", "new", "A"), ("new", "v", "u")]


@pytest.mark.parametrize("sparse", [False, True])
def test_reordered_operator_embedding_preserves_the_linear_image(sparse):
    args = fixture(sparse)
    embedding = OperatorEmbedding(*args)
    assert embedding.row_indices == (2, 0)
    assert embedding.column_indices == (2, 1)
    assert embedding.new_column_indices == (0,)
    assert embedding.old_shape == (2, 2) and embedding.new_shape == (3, 3)
    flux = np.array([2., -1.])
    lifted = embedding.lift(flux)
    np.testing.assert_array_equal(lifted, [0., -1., 2.])
    expected = np.zeros(3)
    expected[list(embedding.row_indices)] = np.asarray(args[0] @ flux).ravel()
    np.testing.assert_array_equal(np.asarray(args[4] @ lifted).ravel(), expected)
    assert embedding.verify_lift(flux, lifted) is True


def test_new_row_coupling_to_an_old_column_rejects_even_when_tiny():
    args = fixture()
    args[4][1, 2] = 1e-300
    with pytest.raises(ValueError): OperatorEmbedding(*args)


@pytest.mark.parametrize("field", ["coefficient", "old_bound"])
def test_one_ulp_changes_are_not_accepted_as_close(field):
    args = fixture()
    if field == "coefficient": args[4][2, 2] = np.nextafter(1., np.inf)
    else: args[5][2, 1] = np.nextafter(5., np.inf)
    with pytest.raises(ValueError): OperatorEmbedding(*args)


@pytest.mark.parametrize("bounds", [[1e-300, 1.], [-1., -1e-300], [2., 1.]])
def test_each_new_column_interval_must_contain_zero(bounds):
    args = fixture()
    args[5][0] = bounds
    with pytest.raises(ValueError): OperatorEmbedding(*args)


def test_fixed_zero_new_column_bounds_are_valid():
    args = fixture()
    args[5][0] = [0., 0.]
    assert OperatorEmbedding(*args).lift(np.zeros(2))[0] == 0.


def test_an_independently_feasible_nonzero_old_flux_remains_feasible():
    old = np.array([[1., -1.]])
    new = np.array([[2., 0., 0.], [3., -1., 1.]])
    old_bounds, new_bounds = np.array([[0., 2.], [0., 2.]]), np.array([[-1., 1.], [0., 2.], [0., 2.]])
    embedding = OperatorEmbedding(old, old_bounds, ("A",), ("u", "v"), new, new_bounds,
                                  ("new_row", "A"), ("new_column", "v", "u"))
    old_flux = np.array([1., 1.])
    assert np.all(old @ old_flux == 0) and np.all(old_flux >= old_bounds[:, 0]) and np.all(old_flux <= old_bounds[:, 1])
    lifted = embedding.lift(old_flux)
    assert np.all(new @ lifted == 0) and np.all(lifted >= new_bounds[:, 0]) and np.all(lifted <= new_bounds[:, 1])


@pytest.mark.parametrize("field", ["old_rows", "new_rows", "old_cols", "new_cols", "missing_row", "missing_col"])
def test_id_maps_require_unique_present_identifiers(field):
    args = fixture()
    if field == "old_rows": args[2] = ("A", "A")
    elif field == "new_rows": args[6] = ("B", "A", "A")
    elif field == "old_cols": args[3] = ("u", "u")
    elif field == "new_cols": args[7] = ("new", "u", "u")
    elif field == "missing_row": args[6] = ("B", "new", "other")
    else: args[7] = ("new", "v", "other")
    with pytest.raises(ValueError): OperatorEmbedding(*args)


@pytest.mark.parametrize("position", [0, 1, 4, 5])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, complex(1., 1.)])
def test_nonfinite_or_complex_primary_operators_and_bounds_reject(position, bad):
    args = fixture()
    if isinstance(bad, complex): args[position] = args[position].astype(complex)
    args[position][0, 0] = bad
    with pytest.raises(ValueError): OperatorEmbedding(*args)


def test_exact_integer_coefficients_are_not_rounded_through_float64():
    integer = 2**53 + 1
    args = [np.array([[integer]], dtype=np.int64), np.array([[0., 1.]]), ("A",), ("u",),
            np.array([[float(integer)]]), np.array([[0., 1.]]), ("A",), ("u",)]
    with pytest.raises(ValueError): OperatorEmbedding(*args)
    args[4] = np.array([[integer]], dtype=np.int64)
    embedding = OperatorEmbedding(*args)
    # Lifting is not a claim that this out-of-bounds old flux is feasible.
    np.testing.assert_array_equal(embedding.lift(np.array([integer], dtype=np.int64)), [integer])


def test_semantic_signed_matrix_zeros_and_signed_zero_bounds_are_equal():
    args = fixture()
    args[0][1, 0] = -0.
    args[5][2, 0] = -0.
    assert OperatorEmbedding(*args).old_shape == (2, 2)


def test_noncanonical_csr_is_rejected_without_silent_duplicate_coalescing():
    old = csr_matrix((np.array([1e16, 1., -1e16]), np.array([0, 0, 0]), np.array([0, 3])), shape=(1, 1))
    before = tuple(a.copy() for a in (old.data, old.indices, old.indptr))
    with pytest.raises(ValueError):
        OperatorEmbedding(old, [[0., 1.]], ("A",), ("u",), np.array([[1.]]), [[0., 1.]], ("A",), ("u",))
    for actual, original in zip((old.data, old.indices, old.indptr), before):
        np.testing.assert_array_equal(actual, original)


def test_stale_canonical_cache_does_not_hide_duplicate_indices():
    old = csr_matrix((np.array([1., 1.]), np.array([0, 0]), np.array([0, 2])), shape=(1, 1))
    old.has_canonical_format = True
    with pytest.raises(ValueError):
        OperatorEmbedding(old, [[0., 1.]], ("A",), ("u",), np.array([[2.]]), [[0., 1.]], ("A",), ("u",))


def test_unsorted_csr_and_other_sparse_formats_require_explicit_caller_normalization():
    args = fixture()
    args[0] = csr_matrix((np.array([-2., 1., 3.]), np.array([1, 0, 1]), np.array([0, 2, 3])), shape=(2, 2))
    with pytest.raises(ValueError): OperatorEmbedding(*args)
    args[0] = csc_matrix(fixture()[0])
    with pytest.raises(ValueError): OperatorEmbedding(*args)


def test_canonical_explicit_signed_zeros_are_valid_without_mutating_csr():
    args = fixture(True)
    args[0] = csr_matrix((np.array([1., -2., -0., 3.]), np.array([0, 1, 0, 1]), np.array([0, 2, 4])), shape=(2, 2))
    before = args[0].data.copy()
    OperatorEmbedding(*args)
    np.testing.assert_array_equal(args[0].data.view(np.uint64), before.view(np.uint64))


def test_lift_preserves_old_float64_bits_and_creates_positive_zero_extras():
    embedding = OperatorEmbedding(*fixture())
    old = np.array([-0., np.nextafter(1., np.inf)])
    original = old.copy()
    result = embedding.lift(old)
    np.testing.assert_array_equal(result[[2, 1]].view(np.uint64), old.view(np.uint64))
    assert result[0].view(np.uint64) == 0
    np.testing.assert_array_equal(old.view(np.uint64), original.view(np.uint64))
    result[2] = 10.
    np.testing.assert_array_equal(old.view(np.uint64), original.view(np.uint64))


def test_verification_rejects_nonzero_extra_and_changed_old_bits():
    embedding = OperatorEmbedding(*fixture())
    old = np.array([-0., 1.])
    for column, value in [(0, 1e-300), (2, 0.), (1, np.nextafter(1., np.inf))]:
        candidate = embedding.lift(old)
        candidate[column] = value
        with pytest.raises(ValueError): embedding.verify_lift(old, candidate)
    candidate = embedding.lift(old)
    candidate[0] = -0.  # Still a mathematical zero new-column flow.
    assert embedding.verify_lift(old, candidate) is True


@pytest.mark.parametrize("bad", [[1.], [1., np.nan], [1., np.inf], [1. + 1j, 2.]])
def test_invalid_old_flux_cannot_be_lifted(bad):
    with pytest.raises(ValueError): OperatorEmbedding(*fixture()).lift(bad)


def test_maps_are_readonly_and_no_primary_matrix_or_bounds_are_retained():
    embedding = OperatorEmbedding(*fixture(True))
    with pytest.raises(FrozenInstanceError): embedding.column_indices = (0, 1)
    assert all(not isinstance(v, np.ndarray) and not issparse(v) for v in vars(embedding).values())


def test_empty_old_operator_has_the_expected_zero_embedding():
    embedding = OperatorEmbedding(np.empty((0, 0)), np.empty((0, 2)), (), (),
        np.array([[3.]]), [[-1., 1.]], ("new_row",), ("new_column",))
    np.testing.assert_array_equal(embedding.lift(np.array([], dtype=float)), [0.])
