"""Synthetic analytic/adapter checks; no source model or ODE is evaluated."""

from copy import deepcopy
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from vhcell.analytic_promoters import AnalyticPromoterRHS, PromoterSchedule


SOURCE = "a" * 64


def fixture(on=2.0, off=3.0, volume=4.0, initial=(0.3, 0.7)):
    """Match the accepted registry layout without analyzing any real XML."""
    clock = ["C", str(Fraction(on)), str(Fraction(off)),
             str((Fraction(on) + Fraction(off)) / Fraction(volume))]
    registry = {"schema": "source_invariant_registry_v1", "passed": True,
        "source_sha256": SOURCE,
        "counts": {"source_species": 3, "stationary_promoter_pairs": 1,
                   "constant_promoter_coordinates": 2},
        "promoter_columns": ["index", "gene", "compartment", "initial_pattern",
                             "kon_parameter", "koff_parameter", "clock"],
        "promoter_rows": [[1, "X", "C", 0, "on", "off", 0]],
        "initial_patterns": [["unused literal reference"]],
        "fast_clock_columns": ["compartment", "kon_fraction", "koff_fraction",
                               "decay_magnitude_per_source_second"],
        "fast_clocks": [clock]}
    return registry, ("ig_X", "P", "ag_X"), np.array([initial[1], 7.0, initial[0]]), {"on": on, "off": off}, {"C": volume}


def schedule(*args, reference_time=0.0, **kwargs):
    return PromoterSchedule(*fixture(*args, **kwargs),
                            expected_source_sha256=SOURCE, reference_time=reference_time)


def independent_values(on, off, volume, a0, i0, elapsed):
    """High precision formula from exact binary inputs, independent of the kernel."""
    with localcontext() as context:
        context.prec = 90
        kon, koff, v, a, i, t = map(Decimal.from_float,
                                   map(float, (on, off, volume, a0, i0, elapsed)))
        if kon + koff == 0:
            return float(a), float(i)
        equilibrium = (a + i) * kon / (kon + koff)
        inactive_equilibrium = (a + i) * koff / (kon + koff)
        transient = (a - equilibrium) * (-(kon + koff) * t / v).exp()
        return float(equilibrium + transient), float(inactive_equilibrium - transient)


@pytest.mark.parametrize("on,off", [(2., 3.), (0., 3.), (2., 0.), (0., 0.)])
def test_general_solution_and_gross_extents(on, off):
    analytic = schedule(on=on, off=off)
    for time in (0., 1e-15, 0.2, 20., 1000.):
        active, inactive = independent_values(on, off, 4., .3, .7, time)
        np.testing.assert_allclose(analytic.values(time), [inactive, active], rtol=4e-15, atol=0)
        np.testing.assert_allclose(analytic.gross_flows(time), [[on * inactive, off * active]], rtol=4e-15, atol=0)


def test_equilibrium_keeps_nonzero_gross_flows_and_zero_pool_is_valid():
    analytic = schedule(on=2., off=3., initial=(2., 3.))
    np.testing.assert_array_equal(analytic.values(200.), [3., 2.])
    np.testing.assert_array_equal(analytic.gross_flows(200.), [[6., 6.]])
    zero = schedule(initial=(0., 0.))
    np.testing.assert_array_equal(zero.values(200.), [0., 0.])
    np.testing.assert_array_equal(zero.gross_flows(200.), [[0., 0.]])


def test_one_rate_decay_does_not_lose_tiny_positive_tail_to_subtraction():
    analytic = schedule(on=0., off=1., volume=1., initial=(1., 0.))
    assert analytic.values(40.)[1] == pytest.approx(np.exp(-40.), rel=2e-15, abs=0)
    assert analytic.values(40.)[1] > 0
    reverse = schedule(on=1., off=0., volume=1., initial=(0., 1.))
    assert reverse.values(40.)[0] == pytest.approx(np.exp(-40.), rel=2e-15, abs=0)


def test_actual_binary_anchor_survives_literal_stationarity_and_rounded_products():
    a0 = np.nextafter(.3, np.inf)
    analytic = schedule(on=3., off=7., initial=(a0, .7), reference_time=11.)
    expected_initial = np.array([.7, a0])
    np.testing.assert_array_equal(analytic.values(11.).view(np.uint64), expected_initial.view(np.uint64))
    expected = independent_values(3., 7., 4., a0, .7, 0.5)
    np.testing.assert_allclose(analytic.values(11.5), expected[::-1], rtol=2e-16, atol=0)
    # Exact binary products differ even though rounded floating products match.
    tiny = np.nextafter(1., np.inf)
    rounded_product = tiny * tiny
    special = schedule(on=tiny, off=1., initial=(rounded_product, tiny))
    assert tiny * tiny - rounded_product == 0.
    assert special.initial_net_extents[0] == Fraction(1, 2**104)
    np.testing.assert_array_equal(special.values(0.), [tiny, rounded_product])


def test_reconstruct_projection_uses_native_order_and_does_not_mutate_inputs():
    args = fixture()
    initial = args[2].copy()
    analytic = PromoterSchedule(*args, expected_source_sha256=SOURCE)
    retained = np.array([-2e-12])
    full = analytic.reconstruct(.2, retained)
    assert analytic.promoter_indices == (0, 2)
    assert analytic.retained_indices == (1,)
    np.testing.assert_array_equal(analytic.project(full), retained)
    np.testing.assert_array_equal(args[2], initial)
    np.testing.assert_array_equal(retained, [-2e-12])
    args[2][:] = 100.
    args[3]["on"] = 100.
    args[0]["promoter_rows"][0][1] = "changed"
    np.testing.assert_array_equal(analytic.values(0.), [.7, .3])
    assert analytic.gross_flows(0.)[0, 0] == 1.4


def test_multiple_pairs_every_promoter_is_reconstructed_once():
    registry, _, _, parameters, volumes = fixture()
    registry["counts"] = {"source_species": 6, "stationary_promoter_pairs": 2,
                          "constant_promoter_coordinates": 4}
    registry["promoter_rows"].append([2, "Y", "C", 0, "on", "off", 0])
    species = ("ag_Y", "P", "ig_X", "ig_Y", "ag_X", "Q")
    initial = np.array([.8, 7., .7, .2, .3, 9.])
    analytic = PromoterSchedule(registry, species, initial, parameters, volumes,
                               expected_source_sha256=SOURCE)
    np.testing.assert_array_equal(analytic.reconstruct(0., [7., 9.]), initial)
    np.testing.assert_array_equal(analytic.gross_flows(0.), [[2. * .7, 3. * .3], [2. * .2, 3. * .8]])
    assert analytic.promoter_indices == (0, 2, 3, 4)


def test_segment_continuation_preserves_age_instead_of_restarting_transient():
    analytic = schedule(reference_time=5.)
    first = analytic.values(8.)
    args = list(fixture())
    args[2] = np.array([first[0], 7., first[1]])
    restarted = PromoterSchedule(*args, expected_source_sha256=SOURCE, reference_time=8.)
    np.testing.assert_allclose(restarted.values(9.), analytic.values(9.), rtol=3e-16, atol=0)
    assert not np.array_equal(analytic.values(9.), analytic.values(6.))


@pytest.mark.parametrize("change", ["source", "schema", "passed", "species", "count", "pair", "parameter", "volume", "initial", "clock"])
def test_bad_source_mapping_or_initializers_reject_before_any_callback(change):
    args = list(deepcopy(fixture()))
    if change == "source": args[0]["source_sha256"] = "b" * 64
    if change == "schema": args[0]["schema"] = "wrong"
    if change == "passed": args[0]["passed"] = False
    if change == "species": args[1] = ("ig_X", "P", "P")
    if change == "count": args[0]["counts"]["constant_promoter_coordinates"] = 3
    if change == "pair": args[0]["promoter_rows"][0][1] = "Y"
    if change == "parameter": args[3]["on"] = -2.
    if change == "volume": args[4]["C"] = 0.
    if change == "initial": args[2][2] = np.nan
    if change == "clock": args[0]["fast_clocks"][0][3] = "0"
    with pytest.raises(ValueError):
        PromoterSchedule(*args, expected_source_sha256=SOURCE)


@pytest.mark.parametrize("time", [-1., np.nan, np.inf])
def test_invalid_time_rejected(time):
    with pytest.raises(ValueError): schedule().values(time)


@pytest.mark.parametrize("field", ["parameter", "volume"])
def test_finite_positive_runtime_values_must_match_source_literals(field):
    args = list(fixture())
    if field == "parameter": args[3]["on"] = np.nextafter(2., np.inf)
    else: args[4]["C"] = np.nextafter(4., np.inf)
    with pytest.raises(ValueError):
        PromoterSchedule(*args, expected_source_sha256=SOURCE)


def test_invalid_state_shapes_and_nonfinite_values_rejected():
    analytic = schedule()
    for state in ([1., 2.], [np.nan]):
        with pytest.raises(ValueError): analytic.reconstruct(0., state)
    with pytest.raises(ValueError): analytic.project([1., 2.])
    with pytest.raises(ValueError): analytic.project([1., np.inf, 2.])


@pytest.mark.parametrize("field", ["initial", "retained", "full", "time", "parameter"])
def test_complex_values_reject_instead_of_discarding_imaginary_parts(field):
    analytic = schedule()
    with pytest.raises(ValueError):
        if field == "initial":
            args = list(fixture())
            args[2] = args[2].astype(complex) + 1j
            PromoterSchedule(*args, expected_source_sha256=SOURCE)
        elif field == "retained": analytic.reconstruct(0., np.array([1. + 1j]))
        elif field == "full": analytic.project(np.array([.7, 7., .3], dtype=complex))
        elif field == "time": analytic.values(np.complex128(1. + 1j))
        else:
            args = list(fixture())
            args[3]["on"] = np.complex128(2. + 1j)
            PromoterSchedule(*args, expected_source_sha256=SOURCE)


class FullStub:
    """Explicit-time synthetic linear RHS; never creates a cell model."""
    def __init__(self, analytic, time=0.):
        self.species = analytic.species
        self.initial_state = analytic.reconstruct(time, [7.])
        self.sparsity = csr_matrix(np.ones((3, 3), dtype=bool))
        self.seen = []

    def __call__(self, time, full):
        self.seen.append((time, full.copy()))
        # Promoter rates are intentionally unrelated: reduced output must discard them.
        return np.array([1000., 2. * full[1] + full[2] + time, -1000.])


def test_wrapper_reconstructs_before_single_delegation_and_projects_jacobian():
    analytic = schedule(reference_time=5.)
    full = FullStub(analytic, 8.)
    reduced = AnalyticPromoterRHS(full, analytic, segment_start=8.)
    state = np.array([-2e-12])
    observed = reduced(1., state)
    assert reduced.species == ("P",)
    assert reduced.sparsity.shape == (1, 1)
    assert reduced.calls == len(full.seen) == 1
    assert full.seen[0][0] == 9.
    np.testing.assert_array_equal(full.seen[0][1], analytic.reconstruct(9., state))
    np.testing.assert_allclose(observed, [2. * state[0] + analytic.values(9.)[1] + 9.])
    np.testing.assert_array_equal(state, [-2e-12])
    # Fixed-time finite differences perturb only the retained coordinate.
    base = reduced(1., np.array([1.]))
    perturbed = reduced(1., np.array([1.001]))
    np.testing.assert_allclose((perturbed - base) / .001, [2.], rtol=1e-12)
    np.testing.assert_array_equal(full.seen[-1][1][[0, 2]], full.seen[-2][1][[0, 2]])


def test_wrapper_rejects_wrong_initial_promoters_order_and_invalid_local_time():
    analytic = schedule()
    full = FullStub(analytic)
    full.initial_state[0] = np.nextafter(full.initial_state[0], np.inf)
    with pytest.raises(ValueError): AnalyticPromoterRHS(full, analytic)
    full = FullStub(analytic)
    full.species = tuple(reversed(full.species))
    with pytest.raises(ValueError): AnalyticPromoterRHS(full, analytic)
    reduced = AnalyticPromoterRHS(FullStub(analytic), analytic)
    with pytest.raises(ValueError): reduced(-.1, [1.])
    assert reduced.calls == 0


def test_asymmetric_retained_pattern_and_jacobian_are_principal_blocks():
    registry, _, _, parameters, volumes = fixture()
    registry["counts"]["source_species"] = 4
    analytic = PromoterSchedule(registry, ("ig_X", "P", "ag_X", "Q"),
        [.7, 7., .3, 9.], parameters, volumes, expected_source_sha256=SOURCE)
    matrix = np.array([[0., 0., 0., 0.], [3., 2., 4., 5.],
                       [0., 0., 0., 0.], [7., 0., 8., 11.]])

    class AsymmetricStub:
        species = analytic.species
        initial_state = np.array([.7, 7., .3, 9.])
        sparsity = csr_matrix(matrix != 0)

        def __call__(self, time, full):
            return matrix @ full

    reduced = AnalyticPromoterRHS(AsymmetricStub(), analytic)
    np.testing.assert_array_equal(reduced.sparsity.toarray(), [[True, True], [False, True]])
    baseline = np.array([7., 9.])
    numerical = np.column_stack([(reduced(.4, baseline + np.eye(2)[j] * .01)
                                  - reduced(.4, baseline)) / .01 for j in range(2)])
    np.testing.assert_allclose(numerical, matrix[np.ix_([1, 3], [1, 3])], rtol=2e-12, atol=0)
