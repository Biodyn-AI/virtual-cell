from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from superiority_protein_external import calibrate, concordance, calibration_split


def test_cross_lab_calibration_maps_units_and_can_ignore_constant_model():
    p=np.arange(12.).reshape(6,2)
    y=4*p+3
    np.testing.assert_allclose(calibrate(p,y,p),y)
    np.testing.assert_allclose(calibrate(np.ones_like(p),y,p),np.tile(y.mean(0),(len(p),1)))


def test_pooled_ordering_returns_chance_for_static_profile():
    y=np.arange(24.).reshape(8,3)
    assert concordance(y,y)==1
    assert concordance(np.ones_like(y),y)==.5
    split=calibration_split('panel',np.array([str(i) for i in range(18)]))
    assert split.sum()==6


def test_conflicting_physical_rows_are_excluded_even_with_a_unique_annotation():
    import openpyxl
    from superiority_protein_external import observed
    workbook=openpyxl.Workbook()
    annotation=workbook.create_sheet('Annotation Panel Trypsin')
    measurement=workbook.create_sheet('Panel Trypsin')
    for row in [('ID','Majority protein IDs'),('1 FOO','P1'),('2 BAR','P2')]:annotation.append(row)
    for row in [('ID','X','Y'),('1 FOO',1,2),('2 BAR',3,4),('1 FOO',8,9),('2 BAR',None,None)]:measurement.append(row)
    np.testing.assert_equal(observed(workbook,'Panel',['Y','X'],['P1','P2']),[[np.nan,4],[np.nan,3]])


def test_orthogonal_reference_ties_and_missing_pairs_have_exact_weights():
    from superiority_protein_reference import rank_accuracy
    y=np.array([[0.,2.],[1.,np.nan],[2.,1.]])
    assert rank_accuracy(y,y)==1
    assert rank_accuracy(y,np.ones_like(y))==.5
