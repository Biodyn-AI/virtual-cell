import numpy as np

from repeat_turnover_arrested_rate import map_group, retained_fraction


def test_isoforms_collapse_and_recognized_gene_disagreement_is_rejected():
    accessions = {'Q00001':'A','Q00002':'B'}
    known = {'A','B'}
    assert map_group('Q00001;Q00001-3;OBSOLETE','A;OLD',accessions,known)==('A',False)
    assert map_group('Q00001-2;Q00001','A',accessions,known)==('A',True)
    assert map_group('Q00001;Q00002','A',accessions,known)==(None,False)
    assert map_group('Q00001','A;B',accessions,known)==(None,False)
    assert map_group('OBSOLETE','A',accessions,known)==(None,False)


def test_rate_offset_is_estimated_only_on_the_supplied_calibration_rows():
    raw=np.array([.01,.03,.02,.016]);target=np.exp(-24*(raw+.04))
    control=target.copy();control[-1]=.9
    predicted,shift=retained_fraction(raw,control,[0,1,2])
    np.testing.assert_allclose(shift,.04)
    np.testing.assert_allclose(predicted,target)
