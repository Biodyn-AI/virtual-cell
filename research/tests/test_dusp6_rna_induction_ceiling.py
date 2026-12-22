from fractions import Fraction
from pathlib import Path
import runpy
import xml.etree.ElementTree as ET

import pytest


proof = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/dusp6_rna_induction_ceiling.py'))


def test_saturation_bound_is_attained_only_at_extreme_production():
    cap = proof['maximum_ratio'](Fraction(2),Fraction(3))
    assert cap == Fraction(5,2)
    for treated in [0,Fraction(1,3),1]:
        for vehicle in [0,Fraction(2,3),1]:
            assert (2+3*treated)/(2+3*vehicle) <= cap
    with pytest.raises(ValueError):
        proof['maximum_ratio'](Fraction(0),Fraction(3))


def test_source_expression_tree_preserves_operations_and_arguments():
    xml = '<math><apply><divide/><ci> x </ci><apply><plus/><cn type="integer">1</cn><ci>x</ci></apply></apply></math>'
    assert proof['expression'](ET.fromstring(xml)[0]) == ('divide','x',('plus','1','x'))
    assert proof['expression'](ET.fromstring(xml.replace('plus','minus'))[0]) != ('divide','x',('plus','1','x'))
