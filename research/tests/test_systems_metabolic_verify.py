"""Independent check of the metabolic verification procedures."""
from io import BytesIO

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from scripts.systems_metabolic_verify import (
    chemical_audit, check_flux, evaluate_text, read_sbml,
)


def test_direct_text_infix_oracle():
    genes = {'ENSG00000000001': 3., 'ENSG00000000002': 2., 'ENSG00000000003': 8.}
    a, b, c = genes
    assert evaluate_text(f'{a} and {b} or {c}', genes) == 5.
    assert evaluate_text(f'{a} and ({b} or {c})', genes) == 3.
    assert evaluate_text(f'{a} or {b} or {c}', genes) == 13./3.
    assert evaluate_text(f'({a} or {b}) or {c}', genes) == 5.25
    assert evaluate_text(f'({a} and {b}) or {c}', genes, maximum=True) == 8.
    assert evaluate_text('', genes) == 1.


def test_raw_xml_check_keeps_direction_and_catalysts():
    xml = b'''<sbml xmlns:fbc="f"><model>
    <parameter id="lo" value="-3"/><parameter id="hi" value="8"/>
    <species id="M_a" fbc:chemicalFormula="H2" fbc:charge="0"/><species id="M_b"/>
    <reaction id="R_r" fbc:lowerFluxBound="lo" fbc:upperFluxBound="hi">
    <listOfReactants><speciesReference species="M_a" stoichiometry="2"/></listOfReactants>
    <listOfProducts><speciesReference species="M_b" stoichiometry="4"/></listOfProducts>
    <fbc:geneProductAssociation><fbc:and>
    <fbc:geneProductRef fbc:geneProduct="G_ENSG00000000001"/>
    <fbc:geneProductRef fbc:geneProduct="G_ENSG00000000002"/>
    </fbc:and></fbc:geneProductAssociation></reaction>
    <fbc:geneProduct fbc:id="G_ENSG00000000001" fbc:name="AA"/>
    <fbc:geneProduct fbc:id="G_ENSG00000000002" fbc:name="BB"/>
    </model></sbml>'''
    raw = read_sbml(BytesIO(xml))
    np.testing.assert_array_equal(raw['matrix'].toarray(), [[-2.], [4.]])
    assert raw['reactions'] == ['r'] and raw['metabolites'] == ['a', 'b']
    assert raw['lower'] == [-3.] and raw['upper'] == [8.]
    assert evaluate_text(raw['rules'][0], dict(zip(raw['genes'], (2., .5)))) == .5
    assert raw['chemistry'] == [('H2', 0), ('', None)]


def test_recompute_balance_and_detect_single_bad_bound():
    s = csc_matrix([[1., -2., 0.], [0., 1., -1.]])
    lo, hi = np.array([4., 0., 0.]), np.array([6., 4., 4.])
    assert check_flux(s, lo, hi, np.array([4., 2., 2.])) == (0., 0.)
    for bad in ([2., 1., 1.], [4., 2., 2.1], [4., 2., np.nan]):
        with pytest.raises(ArithmeticError):
            check_flux(s, lo, hi, np.array(bad))


def test_chemical_audit_excludes_boundaries_and_placeholder_atoms():
    s = csc_matrix([[-2., -2., 1., -2., -2.],
                    [-1., -1., 0., -1., -1.],
                    [ 2.,  1., 0.,  0.,  0.],
                    [ 0.,  0., 0.,  2.,  0.],
                    [ 0.,  0., 0.,  0.,  2.]])
    chemistry = [('H2', 0), ('O2', 0), ('H2O', 0), ('RH2O', 0), ('H2O', 1)]
    assert chemical_audit(s, chemistry) == {
        'one_sided': 1, 'incomplete_or_non_CHNOPS': 1,
        'balanced': 1, 'flagged': 2,
    }
