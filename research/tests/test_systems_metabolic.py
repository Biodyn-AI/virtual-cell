"""Analytical and miniature SBML/MAT fixtures. No study files are required."""
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from vhcell.systems_metabolic import (
    FBC, MetabolicModel, _xml_rule, load_model, parse_rule,
)


A, B, C = ('ENSG%011d' % i for i in range(1, 4))


def toy(**overrides):
    kwargs = dict(
        S=csc_matrix([[1, -1, 0, 0], [0, 1, -1, 0], [0, 0, 1, -1]]),
        reaction_ids=('enter', 'complex', 'alternate', 'exit'),
        metabolite_ids=('m', 'n', 'p'), lower=np.array([2., 0., 0., 0.]),
        upper=np.array([2., 4., 7., 8.]), gene_symbols={A: 'AA', B: 'BB', C: 'MT-CC'},
        rules=(None, parse_rule(f'{A} and {B}'), parse_rule(f'({A} and {B}) or {C}'), C),
    )
    kwargs.update(overrides)
    return MetabolicModel(**kwargs)


def test_nested_factors_computed_on_linear_scale_without_carryover():
    model = toy()
    assert model.symbols == frozenset(('AA', 'BB', 'MT-CC'))
    changes = {'AA': 1., 'BB': -1., 'MT-CC': 2., 'UNKNOWN': -3.}
    np.testing.assert_array_equal(model.capacity_folds(changes), [1, .5, 2.25, 4])
    np.testing.assert_array_equal(model.capacity_folds(changes, alternative='max'), [1, .5, 4, 4])
    np.testing.assert_array_equal(model.capacity_folds({'AA': 1.}), np.ones(4))
    np.testing.assert_array_equal(model.capacity_folds({'MT-CC': -2.}), [1, 1, .625, .25])
    np.testing.assert_array_equal(model.capacity_folds({'mt-cc': -2.}), np.ones(4))
    np.testing.assert_array_equal(model.capacity_folds({}), np.ones(4))
    np.testing.assert_array_equal(model.lower, [2, 0, 0, 0])
    np.testing.assert_array_equal(model.upper, [2, 4, 7, 8])
    with pytest.raises(ValueError):
        model.capacity_folds(changes, alternative='sum')


def test_xml_and_mat_rule_order_and_parentheses():
    xml = ET.fromstring(f'''<fbc:or xmlns:fbc="{FBC[1:-1]}">
        <fbc:geneProductRef fbc:geneProduct="G_{A}"/>
        <fbc:and><fbc:geneProductRef fbc:geneProduct="G_{B}"/>
        <fbc:geneProductRef fbc:geneProduct="G_{C}"/></fbc:and></fbc:or>''')
    assert _xml_rule(xml) == parse_rule(f'{A} or {B} and {C}')
    assert _xml_rule(xml) != parse_rule(f'({A} or {B}) and {C}')
    assert parse_rule('') is None
    with pytest.raises(ValueError):
        _xml_rule(ET.fromstring('<invalid/>'))


@pytest.mark.parametrize('bad', [
    f'{A} | {B}', f'not {A}', '1', 'A', 'AA()', f'({A}', f'{A} or',
    f'{A} and this_is_not_a_gene', 'ENSG123', f'{A} # trailing text',
])
def test_reject_invalid_grammar(bad):
    with pytest.raises(ValueError):
        parse_rule(bad)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf, 1024., -1075., True, '2', None])
def test_no_impossible_protein_change_even_for_unknown_symbol(bad):
    with pytest.raises(ValueError):
        toy().capacity_folds({'UNKNOWN': bad})


@pytest.mark.parametrize('overrides', [
    {'lower': np.array([3, 0, 0, 0])},
    {'upper': np.array([2, np.inf, 0, 0])},
    {'S': csc_matrix(np.eye(4))},
    {'reaction_ids': ('r', 'r', 'r2', 'r3')},
    {'gene_symbols': {A: 'AA', B: 'BB'}},
    {'gene_symbols': {A: 'AA', B: 'BB', C: 'BB'}},
    {'rules': (None, None, A)},
])
def test_reject_ambiguous_network(overrides):
    with pytest.raises(ValueError):
        toy(**overrides)


def test_zero_objective_feasibility_and_residuals():
    model = toy()
    flux = model.feasible_flux()
    np.testing.assert_allclose(flux, [2., 2., 2., 2.], atol=1e-10)
    assert model.balance_error(flux) == (0., 0.)
    assert model.balance_error([3., 2., 2., 2.]) == (1., 1.)
    with pytest.raises(ValueError):
        model.balance_error([np.nan]*4)
    with pytest.raises(ValueError):
        model.balance_error([[2.]*4])
    with pytest.raises(ArithmeticError):
        toy(upper=np.array([2., 1., 7., 8.])).feasible_flux()


def test_pin_check_before_parsing(tmp_path: Path):
    for name in ('human2.xml', 'mcf10a_regp20.mat', 'human1_genes.tsv'):
        (tmp_path/name).write_bytes(b'wrong input bytes')
    for context in ('human', 'mcf10a'):
        with pytest.raises(ValueError, match='SHA-256'):
            load_model(tmp_path, context=context)
    with pytest.raises(ValueError):
        load_model(tmp_path, context='other')
