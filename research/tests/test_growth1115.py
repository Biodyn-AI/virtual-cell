import numpy as np
import pytest

from scripts import growth1115 as g


def toy(site="A", line="a", partner="p", shift=0.0):
    doses = np.array([0.0, 1.0, 2.0, 4.0])
    response = np.outer([100.0, 80.0, 70.0, 30.0], [100.0, 95.0, 85.0, 55.0]) / 100
    response[1:, 1:] += shift
    return g.Grid(site, line, partner, doses, doses.copy(), response)


def test_unit_decision_never_uses_interior():
    grid = toy()
    grid.response[1:, 1:] = 99999
    assert g.scale([grid]) == "viability_percent"
    grid.response[:] = 100 - grid.response
    assert g.scale([grid]) == "inhibition_percent"
    grid.response[:] = (100 - grid.response) / 100
    assert g.scale([grid]) == "viability_fraction"
    grid.response[0, 0] = 45
    with pytest.raises(ValueError):
        g.scale([grid])


def test_repeated_coordinates_are_aligned_before_averaging():
    grid = toy()
    rows = [
        (x, y, grid.response[i, j] + a)
        for i, x in enumerate(grid.x)
        for j, y in enumerate(grid.y)
        for a in [-2, 2]
    ]
    merged = g.aggregate(rows[::-1])
    np.testing.assert_array_equal(merged[2], grid.response)
    assert merged[3] == 2
    with pytest.raises(ValueError):
        g.aggregate(rows[2:])
    with pytest.raises(ValueError):
        g.aggregate(rows + [(0, 0, np.nan)])


def test_only_margins_available_to_query_model():
    first = toy()
    second = toy(shift=60)
    np.testing.assert_equal(g.blind(second).response[0], second.response[0])
    assert np.isnan(g.blind(second).response[1:, 1:]).all()
    np.testing.assert_allclose(g.features(first), g.features(second))
    for k, v in g.references(first).items():
        np.testing.assert_allclose(v, g.references(second)[k])
    np.testing.assert_allclose(g.references(first)["bliss"], first.response[1:, 1:].ravel())


def test_transport_uses_reference_and_preserves_uniform_residual():
    donor = toy(shift=8)
    query = g.blind(toy(site="B", shift=100))
    estimate = g.transport(donor, query)
    for k in ("dose", "dose_residual", "activity_residual"):
        np.testing.assert_allclose(estimate[k], donor.response[1:, 1:].ravel())
    with pytest.raises(ValueError):
        g.transport(donor, toy(site="B", line="b"))
    with pytest.raises(ValueError):
        g.transport(donor, donor)


def test_mixture_has_no_free_offset_and_can_select_a_stronger_model():
    predictions = np.stack([np.zeros(20), np.ones(20) * 10], axis=1)
    weights = g.mixture(predictions, np.full(20, 1.0), np.full(20, 1 / 20))
    assert min(weights) >= 0
    assert sum(weights) == pytest.approx(1)
    assert weights[0] == pytest.approx(0.9, abs=0.02)


def test_nested_generalization_removes_partner_and_site_from_fit():
    roster = [toy(site=s, partner=p) for s in "ABC" for p in "pqrs"]
    train, query = g.partition(roster, "B", "p")
    assert len(query) == 1 and query[0].partner == "p"
    assert all(t.site != "B" and t.partner != "p" for t in train)
    inner = list(g.validation_folds(train, True))
    assert len(inner) == 6
    for fit, hold in inner:
        assert len(fit) == 2
        assert {t.site for t in fit}.isdisjoint(t.site for t in hold)
        assert {t.partner for t in fit}.isdisjoint(t.partner for t in hold)


def test_exact_dose_mask_is_row_major():
    grid = toy()
    other = toy(site="B")
    other.x[1] += 0.001
    assert g.shared_mask(grid, [grid, other]).tolist() == [False] * 3 + [True] * 6


def test_scorer_reselects_pairs():
    matrix = np.array([[1.0, 2.0, 1.0], [9.0, 1.0, -1.0], [9.0, 1.0, -1.0]])
    forecasts = g.with_blends(["candidate", "a", "b"], matrix)
    assert forecasts[0] == ["candidate", "a", "b", "a+b"]
    np.testing.assert_allclose(forecasts[1][:, -1], [1.5, 0, 0])
    assert g.best(np.array([1.0, 2.0, 3.0, 1.5]), forecasts[0])["control"] == "a+b"


def test_complete_field_includes_grids_without_exact_matches():
    roster = [toy(site=s, partner=p) for s in "ABC" for p in "pq"]
    roster[-1].x[1:] *= 1.01
    truth = g.labels(roster)
    points = np.repeat([2, 4, 4, 6, 6, 8], 9)
    scores = g.evaluate(
        roster, ["candidate", "low", "high"], np.column_stack([truth + points, truth - 10, truth + 10])
    )
    assert scores["overall"]["shared"] == 27
    assert scores["overall"]["exact_designs"] == 3
    assert scores["overall"]["absolute"]["candidate"] == pytest.approx(5.0)
    assert scores["overall"]["exact_doses"]["candidate"] == pytest.approx(4.0)


def test_portable_forecasts_ignore_all_query_interiors():
    source = [toy(site=s, partner=p, shift=k) for s in "AB" for k, p in enumerate("pqr")]
    first = toy(site="C", partner="s", shift=1)
    second = toy(site="C", partner="s", shift=10000)
    names, estimates = g.base_models(source, [first], True)
    repeats, perturbed = g.base_models(source, [second], True)
    assert names == repeats
    np.testing.assert_array_equal(estimates, perturbed)
    with pytest.raises(ValueError):
        g.base_models(source, [toy(site="C")], True)
    with pytest.raises(ValueError):
        g.base_models(source, [toy(site="B")], False)
