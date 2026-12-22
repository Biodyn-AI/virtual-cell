"""Independent manufactured-only checks of projected BDF forcing certificates."""
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'independent_projected_forcing', ROOT/'code_history/review_projected_birth_forcing_v1.py')
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)


def descriptor(first=(0.1875, 0.0, 2.0), second=(1.0, 0.0, 0.0)):
    """Order-two native Newton basis: 1, u-1, (u-1)u/2."""
    return {'t_old': 0.0, 't': 1.0, 'order': 2,
            'D': np.array(list(zip(first, second)), dtype='<f8'),
            't_shift': np.array([1.0, 0.0]), 'denom': np.array([1.0, 2.0])}


def binary(value):
    return Fraction.from_float(float(value))


def direct_exact(step, coordinate, u):
    """Direct source Newton expression, independent of power/Bernstein conversion."""
    time = binary(step['t_old']) + u*(binary(step['t'])-binary(step['t_old']))
    total = binary(step['D'][0, coordinate]); product = Fraction(1)
    for index in range(step['order']):
        product *= (time-binary(step['t_shift'][index]))/binary(step['denom'][index])
        total += binary(step['D'][index+1, coordinate])*product
    return total


def test_exact_retained_newton_basis_power_and_bernstein_are_the_same_polynomial():
    step = descriptor()
    power = review.dense_power(step)
    assert power[0] == (Fraction(3, 16), Fraction(-1), Fraction(1))
    assert review.to_bernstein(power[0]) == (Fraction(3, 16), Fraction(-5, 16), Fraction(3, 16))
    assert review.at_power(power[0], Fraction(1, 2)) == Fraction(-1, 16)
    degree_five = {'t_old': 10.0, 't': 12.0, 'order': 5,
                  'D': np.array([[1., 2.], [-3., .5], [4., -2.], [.25, .125],
                                 [-.5, .75], [2., -1.]], dtype='<f8'),
                  # These retained arrays deliberately differ from endpoint-spacing guesses.
                  't_shift': np.array([12., 11.75, 11.5, 11.25, 11.]),
                  'denom': np.array([.25, .5, .75, 1., 1.25])}
    coefficients = review.dense_power(degree_five)
    for coordinate in range(2):
        bernstein = review.to_bernstein(coefficients[coordinate])
        for u in (Fraction(), Fraction(1, 7), Fraction(1, 2), Fraction(6, 7), Fraction(1)):
            expected = direct_exact(degree_five, coordinate, u)
            assert review.at_power(coefficients[coordinate], u) == expected
            assert review.at_bernstein(bernstein, u) == expected


def test_certificate_distinguishes_negative_interior_nonnegative_touch_and_strict_zero():
    negative = review.certify_power((Fraction(3, 16), -1, 1), max_depth=8, max_nodes=511)
    assert negative['status'] == 'FAIL'
    assert review.at_power((Fraction(3, 16), -1, 1), negative['witness_u']) < 0
    touching = review.certify_power((Fraction(1, 4), -1, 1), max_depth=1, max_nodes=3)
    assert touching['status'] == 'PASS' and touching['lower_bound'] == 0
    assert touching['visited_nodes'] == 3
    assert review.certify_power((Fraction(),), max_depth=0, max_nodes=1)['status'] == 'PASS'
    assert review.certify_power((Fraction(),), strict=True,
                                max_depth=0, max_nodes=1)['status'] == 'FAIL'
    # An interior negative Bernstein coefficient is a bound, not a negativity witness.
    non_dyadic_touch = review.certify_power((Fraction(1), -6, 9), max_depth=5, max_nodes=63)
    assert non_dyadic_touch['status'] == 'INCONCLUSIVE'
    assert non_dyadic_touch['witness_u'] is None
    assert review.certify_power((Fraction(1), -6, 9), max_depth=20,
                                max_nodes=1)['status'] == 'INCONCLUSIVE'


def test_dyadic_cover_exact_tiny_signs_and_all_three_domain_conditions():
    positive = (Fraction(1, 4), -1, 1)
    certificate = review.certify_power(positive, max_depth=2, max_nodes=7)
    assert [(leaf['left'], leaf['right']) for leaf in certificate['leaves']] == [
        (Fraction(), Fraction(1, 2)), (Fraction(1, 2), Fraction(1))]
    assert all(leaf['lower_bound'] >= 0 for leaf in certificate['leaves'])
    tiny = Fraction(1, 1 << 1074)
    assert review.certify_power((tiny,), max_depth=0, max_nodes=1)['status'] == 'PASS'
    assert review.certify_power((-tiny,), max_depth=0, max_nodes=1)['status'] == 'FAIL'
    # Positive K is added after amount / retained-divisor decoding.
    audit = review.certify_step(descriptor(first=(.25, 0., 2.)),
                                eif4e_amount_scale=.25, half_saturation=2.0,
                                max_depth=1, max_nodes=3)
    assert audit['status'] == 'PASS'
    assert audit['denominator']['lower_bound'] == 6
    invalid = review.certify_step(descriptor(second=(0., 0., 0.)),
                                  eif4e_amount_scale=1.0, half_saturation=0.0,
                                  max_depth=1, max_nodes=3)
    assert invalid['status'] == 'FAIL'
    failed_rna = review.certify_step(descriptor(),
                                     eif4e_amount_scale=1.0, half_saturation=1.0,
                                     max_depth=1, max_nodes=3)
    assert failed_rna['status'] == 'FAIL' and failed_rna['m_DUSP6']['status'] == 'FAIL'


def test_scalar_float_evaluator_keeps_native_operations_bits_and_rejects_extrapolation():
    step = descriptor(first=(4., 3., 18.), second=(2., -.5, .25))
    for time in (0.0, .125, 1/3, .5, .875, 1.0):
        x = (time-step['t_shift'])/step['denom']
        expected = np.dot(step['D'][1:].T, np.cumprod(x)); expected += step['D'][0]
        actual = review.dense_scalar(step, time)
        assert actual.tobytes() == expected.tobytes()
    for time in (-float.fromhex('0x0.0000000000001p-1022'),
                 np.nextafter(1., np.inf), float('nan'), float('inf'), True, 0):
        with pytest.raises(ValueError):
            review.dense_scalar(step, time)
    with pytest.raises(ValueError):
        review.dense_scalar(step, np.array([.5]))
    negative = descriptor(first=(-float.fromhex('0x0.0000000000001p-1022'), 0., 0.))
    with pytest.raises(ValueError, match='ROUNDED_DOMAIN'):
        review.checked_values(negative, .5, eif4e_amount_scale=1., half_saturation=1.)
    zero = descriptor(first=(-0., 0., 0.), second=(0., 0., 0.))
    before = zero['D'].tobytes()
    review.checked_values(zero, .5, eif4e_amount_scale=1., half_saturation=1.)
    assert zero['D'].tobytes() == before


def test_amount_decode_is_division_and_exact_concentration_uses_the_retained_divisor():
    step = descriptor(first=(.3, 0., 0.), second=(.3, 0., 0.))
    expected = .3/.1
    reciprocal_product = .3*(1./.1)
    assert struct.pack('<d', expected) != struct.pack('<d', reciprocal_product)
    concentration = review.dense_concentrations(step, .5, (.1, .1))
    assert all(struct.pack('<d', float(value)) == struct.pack('<d', expected)
               for value in concentration)
    power = review.concentration_power(step, (.1, .1))
    assert power[1][0] == binary(.3)/binary(.1)
    assert power[1][0] != binary(.3)*binary(1./.1)
    assert power[1][1:] == (Fraction(), Fraction())
    with pytest.raises(ValueError): review.dense_concentrations(step, .5, (.1, 0.))
    # A rejected amount cannot become admissible merely by underflowing to -0.
    negative = descriptor(first=(-float.fromhex('0x0.0000000000001p-1022'), 0., 0.))
    amount = float(review.dense_scalar(negative, .5)[0])
    assert amount < 0 and (amount/2.).hex() == '-0x0.0p+0'
    with pytest.raises(ValueError, match='ROUNDED_AMOUNT_DOMAIN'):
        review.dense_concentrations(negative, .5, (2., 1.))


def test_malformed_descriptors_and_proof_budgets_fail_without_coefficient_repair():
    for field, value in [('order', True), ('order', 0), ('order', 6),
                         ('t_old', 1.0), ('t', float('inf'))]:
        broken = descriptor(); broken[field] = value
        with pytest.raises(ValueError): review.dense_power(broken)
    for field, value in [('D', np.zeros((3, 3))), ('D', np.ones((3, 2), dtype='f4')),
                         ('t_shift', np.array([1.])), ('denom', np.array([1., 0.]))]:
        broken = descriptor(); broken[field] = value
        with pytest.raises(ValueError): review.dense_power(broken)
    for kwargs in ({'max_depth': -1, 'max_nodes': 1}, {'max_depth': 2, 'max_nodes': 0},
                   {'max_depth': True, 'max_nodes': 1}):
        with pytest.raises(ValueError): review.certify_power((Fraction(1),), **kwargs)
    with pytest.raises(ValueError):
        review.certify_step(descriptor(), eif4e_amount_scale=-1.,
                            half_saturation=1., max_depth=1, max_nodes=3)


def test_unit_conversion_and_source_expression_order_are_explicit_without_clock_rescaling():
    step = descriptor(first=(2., 0., 0.), second=(3., 0., 0.))
    constants = {'translation_rate_per_second': .25, 'half_saturation_nM': 2.,
                 'rna_amount_scale': .25, 'eif4e_amount_scale': .2,
                 'reaction_volume_litres': .5, 'native_extent_to_mol': 1e-9,
                 'native_time_unit': 'source_second', 'output_unit': 'mol/source_second'}
    actual = review.birth_mol_per_second(step, .5, constants)
    # Source law retains its parenthesized saturation factor before volume/scaling.
    expected = .25*(2./.25)*((3./.2)/(2.+(3./.2)))*.5*1e-9
    assert struct.pack('<d', actual) == struct.pack('<d', expected)
    adversarial = dict(constants, translation_rate_per_second=.1, half_saturation_nM=.2,
                       rna_amount_scale=1., eif4e_amount_scale=1., reaction_volume_litres=1.)
    grouped = .1*.1*(.1/(.2+.1))*1.*1e-9
    reassociated = .1*.1*.1/(.2+.1)*1.*1e-9
    assert struct.pack('<d', grouped) != struct.pack('<d', reassociated)
    assert struct.pack('<d', review.birth_mol_per_second(
        descriptor(first=(.1, 0., 0.), second=(.1, 0., 0.)), .5, adversarial)) == struct.pack('<d', grouped)
    wrong = dict(constants, native_time_unit='minute')
    with pytest.raises(ValueError): review.birth_mol_per_second(step, .5, wrong)
    for key in ('rna_amount_scale', 'eif4e_amount_scale', 'reaction_volume_litres',
                'native_extent_to_mol'):
        with pytest.raises(ValueError):
            review.birth_mol_per_second(step, .5, dict(constants, **{key: 0.}))
    with pytest.raises(ValueError):
        review.birth_mol_per_second(step, .5, dict(constants, native_extent_to_mol=1.))


def context(**changes):
    metadata = {'coordinate_scales': (2., 4.), 'coordinates': ('m', 'E'),
                'amount_basis': 'manufactured amount', 'concentration_unit': 'nM',
                'clock_unit': 'source_second', 'provenance': 'manufactured shared case'}
    metadata.update(changes)
    return metadata


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode()


def test_complete_certificate_reconstruction_binds_bits_context_counts_and_every_field():
    step = descriptor(first=(.3125, 0., 2.))
    audit = review.expected_certificate(step, context(), max_depth=12, max_nodes=4096)
    assert audit['status'] == 'pass'
    first, second = audit['coordinates']
    assert first['nodes'] == 3 and first['certified_subintervals'] == 2
    assert Fraction(first['initial_bounds']['lower']) < 0
    assert first['negative_witness'] is None and second['nodes'] == 1
    unsigned = dict(audit); digest = unsigned.pop('certificate_sha256')
    assert hashlib.sha256(encoded(unsigned)).hexdigest() == digest
    review.verify_certificate(step, context(), audit)
    # Even a self-consistent replacement hash cannot authenticate a changed proof.
    changed = json.loads(encoded(audit)); changed['coordinates'][0]['nodes'] = 2
    changed['certificate_sha256'] = hashlib.sha256(encoded({k:v for k,v in changed.items()
                                                           if k != 'certificate_sha256'})).hexdigest()
    with pytest.raises(ValueError): review.verify_certificate(step, context(), changed)
    changed = json.loads(encoded(audit)); changed['coordinates'][1]['nodes'] = True
    changed['certificate_sha256'] = hashlib.sha256(encoded({k:v for k,v in changed.items()
                                                           if k != 'certificate_sha256'})).hexdigest()
    with pytest.raises(ValueError): review.verify_certificate(step, context(), changed)
    negative_zero = descriptor(first=(1., -0., 0.))
    positive_zero = descriptor(first=(1., 0., 0.))
    negative = review.expected_certificate(negative_zero, context(), max_depth=0, max_nodes=2)
    positive = review.expected_certificate(positive_zero, context(), max_depth=0, max_nodes=2)
    assert negative['descriptor_sha256'] != positive['descriptor_sha256']
    assert negative['power_sha256'] == positive['power_sha256']
    with pytest.raises(ValueError): review.verify_certificate(step, context(provenance='changed'), audit)


def test_shared_certificate_budget_rejection_and_non_dyadic_ambiguity_are_not_promoted():
    limited = review.expected_certificate(descriptor(first=(.3125, 0., 2.)), context(),
                                          max_depth=12, max_nodes=1)
    assert limited['status'] == 'inconclusive'
    assert [part['nodes'] for part in limited['coordinates']] == [1, 0]
    assert [part['unresolved_subintervals'] for part in limited['coordinates']] == [2, 1]
    non_dyadic = review.expected_certificate(descriptor(first=(4., 3., 18.)), context(),
                                             max_depth=5, max_nodes=63)
    assert non_dyadic['status'] == 'inconclusive'
    rejected = review.expected_certificate(descriptor(), context(), max_depth=12, max_nodes=4096)
    assert rejected['status'] == 'rejected'
    witness = rejected['coordinates'][0]['negative_witness']
    assert Fraction(witness['value']) == direct_exact(descriptor(), 0, Fraction(witness['u'])) < 0
    for options in ({'max_depth': 13, 'max_nodes': 4096},
                    {'max_depth': 12, 'max_nodes': 4097}):
        with pytest.raises(ValueError): review.expected_certificate(descriptor(), context(), **options)


def test_piecewise_selection_rejects_gaps_overlaps_and_context_changes_with_explicit_knots():
    first = descriptor(first=(1., 0., 0.))
    second = descriptor(first=(2., 0., 0.)); second['t_old'] = 1.; second['t'] = 2.
    second['t_shift'] = np.array([2., 1.])
    for owner, expected in (('left', 0), ('right', 1)):
        assert review.piecewise_index((first, second), (context(), context()), 1.,
                                      knot_owner=owner) == expected
    assert review.piecewise_index((first, second), (context(), context()), 0., knot_owner='right') == 0
    assert review.piecewise_index((first, second), (context(), context()), 2., knot_owner='left') == 1
    for query in (-1., np.nextafter(2., np.inf), float('nan')):
        with pytest.raises(ValueError):
            review.piecewise_index((first, second), (context(), context()), query, knot_owner='right')
    for changed in (context(provenance='another case'), context(clock_unit='minute'),
                    context(coordinate_scales=(1., 4.)), context(coordinates=('RNA', 'E'))):
        with pytest.raises(ValueError):
            review.piecewise_index((first, second), (context(), changed), 1., knot_owner='right')
    for start in (.9, 1.1):
        changed = dict(second, t_old=start)
        with pytest.raises(ValueError):
            review.piecewise_index((first, changed), (context(), context()), 1., knot_owner='right')


@pytest.fixture(scope='module')
def producer():
    """Import only the SHA-held pure author module; no model or retained data path."""
    path = ROOT/'src/vhcell/projected_birth_forcing.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == review.AUTHOR_SOURCE_SHA256
    specification = importlib.util.spec_from_file_location('manufactured_forcing_producer', path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    yield module
    assert hashlib.sha256(path.read_bytes()).hexdigest() == review.AUTHOR_SOURCE_SHA256


def constructed(module, raw, metadata=None):
    arguments = {key:value for key,value in raw.items() if key != 'order'}
    return module.DenseStep(**arguments, **(context() if metadata is None else metadata))


def test_held_author_full_certificates_match_the_independent_oracle_for_all_degrees(producer):
    examples = [descriptor(), descriptor(first=(.3125, 0., 2.)),
                descriptor(first=(.25, 0., 2.)), descriptor(first=(4., 3., 18.)),
                descriptor(first=(-0., 0., 0.), second=(0., -0., 0.))]
    for order in range(1, 6):
        differences = np.array([[100., 100.]] + [[(-1.)**i/(i+1), .5/(i+1)]
                                                for i in range(order)], dtype='<f8')
        examples.append({'t_old': 2., 't': 4., 'order': order, 'D': differences,
                         't_shift': np.arange(order, dtype=np.float64)*-.25+4.,
                         'denom': np.arange(1, order+1, dtype=np.float64)*.5})
    for raw in examples:
        author = constructed(producer, raw)
        assert author.power_coefficients() == review.dense_power(raw)
        assert author.descriptor() == review.descriptor_identity(raw, context())
        for depth, nodes in ((0, 1), (1, 3), (12, 4096)):
            report = author.certify_nonnegative(max_depth=depth, max_nodes=nodes)
            assert review.verify_certificate(raw, context(), report) == report
    # A narrow dip near a non-dyadic minimum is not proved safe by coarse samples.
    narrow = descriptor(first=(4.-2.**-48, 3., 18.))
    report = constructed(producer, narrow).certify_nonnegative(max_depth=4)
    review.verify_certificate(narrow, context(), report)
    assert report['status'] == 'inconclusive'


def test_held_author_rounding_domains_amount_decoder_and_unit_conversions(producer):
    raw = descriptor(first=(.3, 0., 0.), second=(.3, 0., 0.))
    metadata = context(coordinate_scales=(.1, .1))
    author = constructed(producer, raw, metadata)
    for time in (0., .125, 1/3, .5, .875, 1.):
        assert author.evaluate_amounts(time).tobytes() == review.dense_scalar(raw, time).tobytes()
        assert author.evaluate_concentrations(time).tobytes() == review.dense_concentrations(
            raw, time, metadata['coordinate_scales']).tobytes()
    rate = producer.native_birth_rate(.1, .1, kappa=.1, Km=.2, source_volume=.7,
                                      concentration_unit='nM', clock_unit='source_second',
                                      provenance='manufactured rate grouping')
    assert struct.pack('<d', rate) == struct.pack('<d', .1*.1*(.1/(.2+.1))*.7*1e-9)
    for q, volume in ((.25, 2.), (1e-30, .7), (-0., .5)):
        actual = producer.concentration_rate_per_minute(q, target_volume=volume,
                                                        rate_clock_unit='source_second',
                                                        provenance='manufactured target')
        expected = review.reference_rate_per_minute(q, volume, clock_unit='source_second')
        assert struct.pack('<d', actual) == struct.pack('<d', expected)
    with pytest.raises(ValueError):
        producer.native_birth_rate(.1, .1, kappa=.1, Km=0., source_volume=.7,
                                    concentration_unit='nM', clock_unit='source_second',
                                    provenance='manufactured strict denominator')


def test_held_author_piecewise_owner_and_immutable_binary_input_binding(producer):
    first = descriptor(first=(1., -0., 0.)); second = descriptor(first=(2., 0., 0.))
    second.update(t_old=1., t=2., t_shift=np.array([2., 1.]))
    originals = (first['D'].tobytes(), second['D'].tobytes())
    author_steps = tuple(constructed(producer, raw) for raw in (first, second))
    for owner in ('left', 'right'):
        piece = producer.PiecewiseProjection(author_steps, knot_owner=owner)
        for time in (0., .5, 1., 1.5, 2.):
            assert piece.step_index(time) == review.piecewise_index(
                (first, second), (context(), context()), time, knot_owner=owner)
    changed = constructed(producer, second, context(provenance='different case'))
    with pytest.raises(ValueError):
        producer.PiecewiseProjection((author_steps[0], changed), knot_owner='right')
    identity = author_steps[0].descriptor_sha256
    first['D'][:] = -100.
    assert author_steps[0].descriptor_sha256 == identity
    assert author_steps[0].D[1][0].hex() == '-0x0.0p+0'
    assert second['D'].tobytes() == originals[1]
    for bad in (True, 2**53+1, 10**400, float('nan'), complex(1, 0)):
        with pytest.raises((TypeError, ValueError)):
            producer.DenseStep(t_old=0., t=1., D=((bad, 1.), (0., 0.)),
                               t_shift=(1.,), denom=(1.,), **context())
