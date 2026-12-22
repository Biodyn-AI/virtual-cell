from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_fzr1_identity_transfer import find_mouse_cofactor, donor_component


def test_mouse_source_requires_exact_gene_token_and_accession():
    header = ['Gene Names', 'Refseq mRNA ID', 'MGI ID', 'mRNA half-life experiment [h]',
              'mRNA half-life replicate [h]', 'mRNA half-life average [h]']
    cofactor = ['Fzr1;Fyr;Fzr', 'NM_019757','MGI:1926790',7.66,9.49,8.52]
    cadherin = ['Cdh11', 'NM_009866', 'MGI:99217',10.,12.,11.]
    assert find_mouse_cofactor(header, [cadherin, cofactor]) == [7.66,9.49,8.52]
    with pytest.raises(ValueError):
        find_mouse_cofactor(header, [cadherin])
    with pytest.raises(ValueError):
        find_mouse_cofactor(header, [cofactor, cofactor])
    with pytest.raises(ValueError):
        find_mouse_cofactor(header, [['Fzr1', 'NM_009866', *cofactor[2:]]])


def test_low_coverage_cannot_become_a_constant_forecast():
    assert donor_component([20, 20, 8, 20, 20, 20], [1.]*6, 8.52, 'persist', None) is None
    flat = donor_component([20]*6, [1.]*6, 8.52, 'persist', None)
    assert flat == pytest.approx([0.]*4)
    declining = donor_component([20,20,15,15,10,10], [1.]*6, 8.52, 'persist', None)
    assert 0 > declining[1] > declining[2] > declining[3] > -1
