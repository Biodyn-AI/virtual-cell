import numpy as np
from repeat_erythrocyte_dpg import (
    empirical,
    future_ratio,
    mechanistic,
    modify_model,
)


def test_native_prediction_uses_ratios_within_each_simulated_unit():
    curves = np.array([[8, 4, 2], [4, 2, 1]], dtype=float)
    np.testing.assert_allclose(future_ratio(curves, [0, 7, 14], 7, 14), [0.5, 0.5])


def test_prefix_changes_posterior_when_both_physical_trajectories_are_possible():
    curve = np.array([[1, 0.25, 0.05], [1, 0.8, 0.7]])
    p = [(0, 7, 14, 0.26), (0, 7, 14, 0.79)]
    assert (
        mechanistic(curve, [0, 7, 14], p, [0.5, 2], 1)[0]
        < mechanistic(curve, [0, 7, 14], p, [0.5, 2], 1)[1]
    )


def test_constant_exponential_is_recovered_by_the_unshrunk_log_rate():
    historical = [(0, 7, 14, 0.5, 0.5), (1, 7, 14, 0.7, 0.6)]
    field = empirical([(3, 7, 14, 0.5)], historical)
    np.testing.assert_allclose(field["log_rate/1"], [0.5 ** (7 / 4)])


def test_only_named_rate_and_guanosine_terms_change():
    xml = """<sbml xmlns="urn:unit"><model><listOfSpecies>
      <species id="g" name="GUO" initialAmount="9"/></listOfSpecies><listOfReactions>
      <reaction name="BPGSP9"><kineticLaw><listOfParameters><parameter id="k16" value="0.19"/></listOfParameters></kineticLaw></reaction>
      <reaction name="pH_modified"><kineticLaw><listOfParameters><parameter id="k" value="1"/></listOfParameters></kineticLaw></reaction>
      </listOfReactions></model></sbml>"""
    import xml.etree.ElementTree as ET

    tree = ET.fromstring(modify_model(xml, 2, 1.5, False))
    assert tree.find(".//{*}species").get("initialAmount") == "0"
    assert float(tree.find(".//{*}parameter[@id='k16']").get("value")) == 0.38
    assert float(tree.find(".//{*}parameter[@id='k']").get("value")) == 1.5


def test_published_ph_discriminant_is_preserved_at_positive_values():
    import xml.etree.ElementTree as ET

    from repeat_erythrocyte_dpg import bounded_discriminant

    source = ET.fromstring(
        '<kineticLaw xmlns:m="http://www.w3.org/1998/Math/MathML"><m:math><m:apply><m:power/><m:apply><m:minus/><m:ci>A</m:ci><m:ci>B</m:ci></m:apply><m:cn>0.5</m:cn></m:apply></m:math></kineticLaw>'
    )
    bounded_discriminant(source)
    division = source.find(".//{*}apply/{*}apply")
    assert division[0].tag.endswith("}divide")
    assert division[-1].text == "2"
    add = division[1]
    assert add[0].tag.endswith("}plus") and add[2][0].tag.endswith("}abs")
    assert ET.tostring(add[1]) == ET.tostring(add[2][1])


def test_unbounded_censoring_gives_exact_extrema_for_nonnegative_forecasts():
    from repeat_erythrocyte_dpg_review import gain_bounds

    own = np.array([0.15, 2.0])
    rival = np.array([[0.10, 0.5], [0.20, 2.5]])
    lo, hi = gain_bounds(own, rival, np.array([0.1, np.nan]))
    np.testing.assert_allclose(lo[:, 0], [-0.05, 0.05])
    np.testing.assert_allclose(lo[:, 1], [-1.5, -0.5])
    np.testing.assert_allclose(hi[:, 1], [1.5, 0.5])
