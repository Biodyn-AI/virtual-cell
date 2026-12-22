import numpy as np
from repeat_turnover_boston_early import early_evidence,inventory


def test_six_hour_eligibility_requires_two_unique_peptides_two_ratios_and_both_labels():
    assert early_evidence([b'2',b'2',b'.25',b'10',b'25'])==.8
    for i,invalid in enumerate((b'1',b'1',b'0',b'0',b'')):
        row=[b'2',b'2',b'.25',b'10',b'25'];row[i]=invalid
        assert np.isnan(early_evidence(row))


def test_renamed_raw_files_are_counted_as_same_acquisition():
    grouped={'a':[dict(fileName='X.raw',checksum='q')],'b':[dict(fileName='Y.raw',checksum='q')]}
    result=inventory(grouped)
    assert result['a/b']['common_names']==0
    assert result['a/b']['common_content']==1
