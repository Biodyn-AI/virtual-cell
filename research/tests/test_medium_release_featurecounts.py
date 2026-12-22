from io import StringIO
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_medium_release_featurecounts import compare_file


def test_raw_member_identity_counts_length_and_total():
    raw='# Program:featureCounts v1.5.1\nGeneid\tChr\tStart\tEnd\tStrand\tLength\tSample01/accepted_hits.bam\nCCNE2\tchr8\t1\t8\t+\t8\t12\nOTHER\tchr9\t1\t2\t+\t2\t7\n'
    assert compare_file(StringIO(raw),{'CCNE2':(8,12)},19)==(2,1)
    with pytest.raises(ValueError):
        compare_file(StringIO(raw),{'CCNE2':(8,11)},19)
